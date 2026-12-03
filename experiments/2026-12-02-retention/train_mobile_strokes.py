"""Train the loaded wrist after the camera-selected low-drag preparation; swap the recorded repeat."""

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

from sim.retention_wrist_response import STROKES


def main(out, workers):
    base = read(out / "base-policy.json")
    bank = {"active": base}
    for change, first, second in product(
        (4, 10), range(len(STROKES)), range(len(STROKES))
    ):
        if first == second == 0:
            continue
        wrist = {
            "ticks": [change, 32],
            "first": {"action": first},
            "second": [{"action": second}] * len(STROKES),
        }
        bank[f"{change}-{first}-{second}"] = dict(base, wrist_response=wrist)
    fits = read(out / "mobile-tip-selection.json")
    plans = read(out / "mobile-pretilt-selection.json")
    fit = read(out.parent / "preposition/empty-pitch-fit.json")["parameters"]
    poses = read(out / "loaded-poses.json")
    shapes = read(out / "rounded-shapes.json")
    clips = {
        c["repeat"]: c
        for c in read(out.parent / "cross-profile6/clips.json")
        if c["measured_profile"] == "tip-low"
    }
    rows = load(out / "mobile-tip-tracks.jsonl.gz")
    work = []
    records = {}
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(bank,)) as pool:
        for tr in (1, 2):
            model = fits[str(tr)]
            recipe = plans[str(tr)]["options"]
            train = []
            test = []
            for r in rows:
                if (r["key"], r["regime"]) != (model["shape"], model["regime"]):
                    continue
                rep = r["repeat"]
                scene = tip_scene(
                    clips[rep], r, shapes[r["key"]], poses, 6 if rep == tr else 60
                )
                if rep == tr:
                    train.extend(
                        task(scene, recipe, k, fit, f, k)
                        for f in (1, 0.5)
                        for k in bank
                    )
                else:
                    test.append(scene)
            short = list(pool.map(evaluate, train, chunksize=4))
            write_rows(out / f"mobile-strokes-train-{tr}.jsonl.gz", short)
            scores = {k: preparation_score(short, k) for k in bank}
            winner = max(scores, key=scores.get)
            records[tr] = {"choice": winner, "policy": bank[winner], "scores": scores}
            work.extend(
                task(c, recipe, name, fit, f, key)
                for c in test
                for f in (1, 0.5)
                for name, key in [("prior", "active"), ("trained", winner)]
            )
        checked = list(pool.map(evaluate, work, chunksize=1))
    save(out / "mobile-strokes-selection.json", records)
    assert all(r["admitted"] for r in checked)
    write_rows(out / "mobile-strokes-cpu.jsonl.gz", checked)
    write_rows(
        out / "mobile-strokes-paired.jsonl.gz",
        gpu_checks(work, checked, base, batch_size=32, actor_configs=bank),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=18)
    a = p.parse_args()
    main(a.out, a.workers)
