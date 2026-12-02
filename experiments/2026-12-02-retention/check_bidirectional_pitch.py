"""Train an ordinary upward empty-wrist approach and return, testing the tradeoff between travel and tray grade."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_empty_level import run
from train_projected_roll import init_generic
from train_return_axis import hard, read


def collect(seed, n, horizon, recipes, cfg, workers):
    cases = hard(seed, n, horizon)
    pol = [("response", cfg)]
    tasks = [(c, r, "response") for c in cases for r in recipes]
    with ProcessPoolExecutor(
        workers, initializer=init_generic, initargs=(pol,)
    ) as pool:
        rows = list(pool.map(run, tasks, chunksize=3))
    return [
        {
            "id": r["id"],
            "option": i % len(recipes),
            "time_s": r["time_s"],
            "full": r["censored"],
            "latch": r["latched_low"],
            "admitted": r["admitted"],
            "encoder": r.get("preparation", {}).get("encoder"),
        }
        for i, r in enumerate(rows)
    ]


def ranking(cells, n):
    gains = []
    blocked = np.zeros(n, bool)
    for rs in cells:
        v = np.array([r["time_s"] for r in rs]).reshape(-1, n)
        gains.append((v - v[:, :1]).mean(0))
        blocked |= (
            np.array([r["latch"] or not r["admitted"] for r in rs])
            .reshape(-1, n)
            .any(0)
        )
    return np.where(blocked, -1e5, np.mean(gains, axis=0) + 0.7 * np.min(gains, axis=0))


def main(out, workers):
    cfg = read(out / "policy.json")
    # Positive-direction preparation is an existing motion to 2352, followed by the designated ordinary hold.
    recipes = [
        {},
        *[
            {
                "empty_wrist_directions": [0, 1],
                "empty_release_roll": r,
                "empty_release_pitch": p,
            }
            for r in (2089, 2093, 2097)
            for p in (2315, 2317, 2319, 2323, 2327, 2335, 2343)
        ],
    ]
    groups = []
    for seed in (876017, 415153):
        rs = collect(seed, 48, 8, recipes, cfg, workers)
        write_rows(out / f"upward-train-{seed}.jsonl.gz", rs)
        groups.append(rs)
    scores = ranking(groups, len(recipes))
    order = [
        0,
        *[int(i) for i in np.argsort(-scores, kind="stable") if i and scores[i] > -1e4][
            :4
        ],
    ]
    short = [recipes[i] for i in order]
    groups = []
    for seed in (741337, 267431):
        rs = collect(seed, 72, 12, short, cfg, workers)
        write_rows(out / f"upward-select-{seed}.jsonl.gz", rs)
        groups.append(rs)
    check = ranking(groups, len(short))
    winner = order[int(check.argmax())]
    save(
        out / "upward-fit.json",
        {
            "recipes": recipes,
            "train": scores.tolist(),
            "shortlist": order,
            "selection": check.tolist(),
            "selected": winner,
        },
    )
    # Independently compare the best upward setup even if the original wins selection.
    if len(order) > 1:
        runner = order[1 + int(np.argmax(check[1:]))]
        for seed in (633643,):
            rs = collect(seed, 72, 60, [{}, recipes[runner]], cfg, workers)
            write_rows(out / f"upward-check-{seed}.jsonl.gz", rs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=14)
    a = p.parse_args()
    main(a.out, a.workers)
