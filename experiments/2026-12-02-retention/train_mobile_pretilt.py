"""Retrain reachable empty-wrist paths on the faster, camera-selected tipward contact models."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from check_tip_mobility import tip_scene
from fit_wrist_response import load
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks, preparation_score, task
from train_return_axis import read


def routes():
    result = {"original": {}}
    for roll, pitch, path in product(
        (2097, 2091, 2083, 2076),
        (2314, 2315, 2322, 2332),
        ("direct", "stepped", "return"),
    ):
        cfg = {
            "empty_wrist_directions": [0, 0],
            "empty_release_roll": roll,
            "empty_release_pitch": pitch,
        }
        if path == "stepped":
            cfg["empty_stepped_pitch"] = True
        if path == "return":
            cfg["empty_pitch_waypoint"] = 2314
        result[f"{roll}-{pitch}-{path}"] = cfg
    return result


def main(out, workers):
    shapes = read(out / "rounded-shapes.json")
    models = read(out / "mobile-tip-selection.json")
    base = read(out / "base-policy.json")
    fit = read(out.parent / "preposition/empty-pitch-fit.json")["parameters"]
    rows = load(out / "mobile-tip-tracks.jsonl.gz")
    clips = {
        c["repeat"]: c
        for c in read(out.parent / "cross-profile6/clips.json")
        if c["measured_profile"] == "tip-low"
    }
    poses = read(out / "loaded-poses.json")
    bank = routes()
    selected = {}
    work = []
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=({"active": base},)
    ) as pool:
        for train in (1, 2):
            fold = models[str(train)]
            cs = {1: [], 2: []}
            for r in rows:
                if (r["key"], r["regime"]) != (fold["shape"], fold["regime"]):
                    continue
                rep = r["repeat"]
                cs[rep].append(
                    tip_scene(
                        clips[rep],
                        r,
                        shapes[r["key"]],
                        poses,
                        6 if train == rep else 60,
                    )
                )
            tr = [
                task(c, opt, k, fit, f, "active")
                for c in cs[train]
                for f in (1, 0.5)
                for k, opt in bank.items()
            ]
            rr = list(pool.map(evaluate, tr, chunksize=2))
            write_rows(out / f"mobile-pretilt-train-{train}.jsonl.gz", rr)
            scores = {k: preparation_score(rr, k) for k in bank}
            best = max(scores, key=scores.get)
            selected[train] = {"choice": best, "options": bank[best], "scores": scores}
            for c in cs[3 - train]:
                for f in (1, 0.5):
                    for tag, key in [
                        ("original", "original"),
                        ("previous", "2097-2315-direct"),
                        ("trained", best),
                    ]:
                        for actor in ("fixed", "active"):
                            work.append(task(c, bank[key], tag, fit, f, actor))
        checked = list(pool.map(evaluate, work, chunksize=1))
    save(out / "mobile-pretilt-selection.json", selected)
    write_rows(out / "mobile-pretilt-cpu.jsonl.gz", checked)
    write_rows(
        out / "mobile-pretilt-paired.jsonl.gz",
        gpu_checks(work, checked, base, batch_size=24),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    main(a.out, a.workers)
