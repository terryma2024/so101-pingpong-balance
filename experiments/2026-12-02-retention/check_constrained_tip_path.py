"""Refine the wrist path under hard native loss-time constraints and check frozen wrist policies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from check_tip_mobility import tip_scene
from fit_tip_path_direction import constraints, directions
from refine_tip_departures import FIT, RESERVE, init, roll, shape, vector
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks
from train_return_axis import read
from train_surveyed_lift import inputs, jobs


def path_candidates(start, endpoint):
    rng = np.random.default_rng(734383)
    a, b = vector(start), vector(endpoint)
    ds = directions()
    points = [a + (b - a) * f for f in np.linspace(0, 1, 17)]
    while len(points) < 192:
        center = a + (b - a) * rng.uniform(0, 1)
        perturbation = rng.normal(size=len(ds)) @ ds
        p = center + rng.uniform(0.15, 1.4) * perturbation
        if constraints(p):
            points.append(p)
    return {f"path-{j:03d}": shape(p) for j, p in enumerate(points)}


def main(out, workers):
    clips = {
        c["repeat"]: c
        for c in read(out.parent / "cross-profile6/clips.json")
        if c["measured_profile"] == "tip-low"
    }
    limits = {c["repeat"]: c["bracket_s"] for c in read(out / "tip-departures.json")}
    poses = read(out.parent / "position-opening6/loaded-poses.json")
    shapes = read(out / "refined-surfaces.json")
    directions_fit = read(out / "path-direction-frozen.json")
    root, endpoint = next((k, v) for k, v in directions_fit.items() if k != v["key"])
    bank = path_candidates(shapes[root], endpoint["geometry"])
    with ProcessPoolExecutor(workers, initializer=init) as pool:

        def predict(keys, settings):
            return list(
                pool.map(
                    roll,
                    [
                        (c, k, bank[k], mu, spin, poses)
                        for k in keys
                        for c in clips.values()
                        for mu, spin in settings
                    ],
                    chunksize=3,
                )
            )

        rows = predict(bank, FIT)
        write_rows(out / "path-constrained-search.jsonl.gz", rows)
        eligible = {}
        for k in bank:
            trials = [r for r in rows if r["key"] == k]
            if all(
                r["rmse"] is not None
                and limits[r["repeat"]][0] + 0.030
                <= r["fall"]
                <= limits[r["repeat"]][1] - 0.005
                for r in trials
            ):
                eligible[k] = max(
                    np.mean([r["rmse"] for r in trials if r["repeat"] == rep])
                    for rep in clips
                )
        key = min(eligible, key=eligible.get)
        save(
            out / "path-constrained-frozen.json",
            {
                "root": root,
                "key": key,
                "geometry": bank[key],
                "eligible": len(eligible),
                "worst_fit_rms_mm": eligible[key],
            },
        )
        selected_rows = [r for r in rows if r["key"] == key] + predict([key], RESERVE)
    passive = [
        (
            tip_scene(clips[r["repeat"]], r, bank[key], poses, 2.5),
            {},
            "fixed",
            "passive",
        )
        for r in selected_rows
    ]
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=({},)) as pool:
        cpu = list(pool.map(evaluate, passive))
    checked = gpu_checks(passive, cpu, None, batch_size=16)
    qualified = []
    for r, s in zip(selected_rows, checked, strict=True):
        lo, hi = limits[r["repeat"]]
        assert abs(r["fall"] - s["time_s"]) < 1e-9
        qualified.append(
            dict(
                r,
                gpu_s=s["gpu"]["time_s"],
                both_in_window=all(
                    lo <= t <= hi for t in (r["fall"], s["gpu"]["time_s"])
                ),
            )
        )
    write_rows(out / "path-constrained-verified.jsonl.gz", qualified)
    if not all(r["both_in_window"] for r in qualified):
        return
    folds = read(out / "matched-control-selection.json")
    base, motors, _ = inputs(out)
    configs = {"active": base}
    tasks = []
    for r in selected_rows:
        rep = r["repeat"]
        c = tip_scene(clips[rep], r, bank[key], poses, 60)
        f = folds[str(3 - rep)]
        assert f["controller"] == "active"
        tasks.extend(
            jobs(
                [c], {"recorded": {}, "selected": f["preparation"]}, motors, ["active"]
            )
        )
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=(configs,)
    ) as pool:
        results = list(pool.map(evaluate, tasks, chunksize=2))
    write_rows(
        out / "path-constrained-wrist.jsonl.gz",
        gpu_checks(tasks, results, base, batch_size=32),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    a = parser.parse_args()
    main(a.out, a.workers)
