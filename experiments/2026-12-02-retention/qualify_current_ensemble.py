"""Keep current-mount models consistent with observed still holds and hand-clear falls."""

import argparse
import itertools
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from current_fixed_replay import init as fixed_init
from current_fixed_replay import run as fixed_run
from current_motion_fit import BASE, TRAIN, init, parameters, replay
from qualify_contact import cases
from response_forecast import SHAPES
from train_camera_feedback import save

from sim.retention_env import DATA


def main(out, workers):
    clips = json.loads((out / "recordings.json").read_bytes())
    params = [(*p, *s) for p, s in itertools.product(parameters(), SHAPES)]
    with ProcessPoolExecutor(workers, initializer=init, initargs=(clips,)) as pool:
        rows = list(pool.map(replay, itertools.product(TRAIN, params), chunksize=8))
    by = defaultdict(list)
    for r in rows:
        by[tuple(r["parameters"])].append(r["rmse_mm"] + r["before_rmse_mm"])
    order = sorted(params, key=lambda p: np.mean(by[p]))
    groups = defaultdict(set)
    shortlist = []
    for p in order:
        slopes = groups[(p[1:3], p[6:])]
        if len(slopes) < 3 and p[4:6] not in slopes:
            slopes.add(p[4:6])
            shortlist.append(p)
    baseline = (*BASE, *SHAPES[0])
    if baseline not in shortlist:
        shortlist.append(baseline)
    physical = list(cases())
    tasks = [
        (
            str(i),
            p,
            n,
            q,
            xy,
            v,
            h if bounds is None else 2 * (float(bounds[1]) + 0.5) + 0.2,
            bounds,
            spin,
        )
        for i, p in enumerate(shortlist)
        for n, q, xy, v, h, bounds in physical
        for spin in ((0, 1) if bounds is not None else (1,))
    ]
    with ProcessPoolExecutor(workers, initializer=fixed_init) as pool:
        controls = list(pool.map(fixed_run, tasks, chunksize=2))
    trials = []
    for i, p in enumerate(shortlist):
        selected = [r for r in controls if r["model"] == str(i)]
        checks = {}
        for n, _, _, _, _, bounds in physical:
            cell = [r for r in selected if r["name"] == n]
            if bounds is None:
                passed = all(r["held"] for r in cell)
            else:
                median = np.median([r["duration_s"] for r in cell])
                # Censoring above this cap by itself puts the two-spin median
                # outside the tolerance even if the other spin falls immediately.
                passed = (
                    not any(r["held"] for r in cell)
                    and bounds[0] - 0.5 <= median <= bounds[1] + 0.5
                )
            checks[n] = bool(passed)
        trials.append(
            {
                "parameters": p,
                "training_score_mm": float(np.mean(by[p])),
                "checks": checks,
                "passed": all(checks.values()),
                "fixed_records": selected,
            }
        )
    feasible = sorted(
        [r for r in trials if r["passed"]], key=lambda r: r["training_score_mm"]
    )
    if not feasible:
        raise ValueError("no compatible physical model in shortlist")
    ensemble = []
    for r in feasible:
        p = r["parameters"]
        if not any(p[1:3] + p[6:] == q[1:3] + q[6:] for q in ensemble):
            ensemble.append(p)
        if len(ensemble) == 3:
            break
    with ProcessPoolExecutor(workers, initializer=init, initargs=(clips,)) as pool:
        held = list(
            pool.map(
                replay,
                itertools.product([n for n in clips if n not in TRAIN], ensemble),
            )
        )
    tracks = {}
    init(clips)

    for name in [*TRAIN, *(n for n in clips if n not in TRAIN)]:
        c = clips[name]
        meta = json.loads((DATA / (name + ".json")).read_bytes())
        stop = meta.get("end_control_s", meta.get("guard_time_s", 1.5))
        item = {
            "time_s": c["camera_s"],
            "camera": c["camera_mm"],
            "origin": c["start_mm"],
            "command_stop_s": stop,
        }
        for label, parameter in (("baseline", baseline), ("qualified", ensemble[0])):
            track = replay((name, parameter), include_track=True)
            if not np.isfinite(track).all():
                raise ValueError(
                    "selected model lost support before the last observed frame"
                )
            item[label] = track.tolist()
        tracks[name] = item
    save(out / "tracks.json", tracks)
    save(
        out / "qualified.json",
        {
            "candidate_count": len(params),
            "shortlist": trials,
            "passed_count": len(feasible),
            "ensemble": ensemble,
            "moving_validation": held,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    main(args.out, args.workers)
