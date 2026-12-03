"""Transfer the frozen pitch target to three new broad release panels, preserving each roll hold."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from settled_roll_study import write_rows
from train_camera_feedback import save
from train_empty_level import run
from train_loaded_opening import initialize
from train_position_opening import cells
from train_return_axis import read


def main(out, workers):
    selected = read(out / "pretilt-selection.json").values()
    candidates = {
        tuple(x["target"].get(k) for k in ("empty_release_roll", "empty_release_pitch"))
        for x in selected
    }
    if len(candidates) != 1:
        raise ValueError("held-release folds disagree on the target")
    ((historical_roll, pitch),) = candidates
    assert historical_roll == 2097
    base = read(out / "base-policy.json")
    direct = dict(base, empty_wrist_directions=[0, 0], empty_release_pitch=pitch)
    save(out / "direct-pitch-policy.json", direct)
    fit = read(out.parent / "preposition/empty-pitch-fit.json")["parameters"]
    recipes = {
        "prior": {"empty_wrist_directions": base["empty_wrist_directions"]},
        "prior-fit": {
            "empty_wrist_directions": base["empty_wrist_directions"],
            "empty_pitch_fit": fit,
        },
        "trained": {
            "empty_wrist_directions": [0, 0],
            "empty_release_pitch": pitch,
            "empty_pitch_fit": fit,
        },
    }
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=({k: base for k in recipes},)
    ) as pool:
        for seed in (613849, 520453, 962531):
            jobs = [
                (c, opt, k) for c in cells(seed, 48, 60) for k, opt in recipes.items()
            ]
            rr = list(pool.map(run, jobs, chunksize=2))
            write_rows(out / f"pretilt-transfer-{seed}.jsonl.gz", rr)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    main(a.out, a.workers)
