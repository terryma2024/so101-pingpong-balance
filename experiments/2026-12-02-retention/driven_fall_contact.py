"""Decouple static and moving rolling resistance and test the recorded raised-tip fall."""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from current_fixed_replay import init as fixed_init
from current_fixed_replay import run as fixed_run
from qualify_contact import cases
from recorded_takeover import init_worker, replay
from response_forecast import SHAPES
from train_camera_feedback import save


def main(out, workers):
    anchors = json.loads((out / "takeover-states.json").read_bytes())
    (c,) = [
        a
        for a in anchors
        if a["name"] == "nov30-lifted-pulse-real" and a["radius"] == 3
    ]
    params = [
        (0.08, drag, 0.0008, speed, x, y, *shape)
        for drag, speed, x, y, shape in itertools.product(
            (0.00010, 0.00015, 0.00020, 0.00030),
            (0.002, 0.008),
            (-0.35, 0.0, 0.35),
            (-0.35, 0.0, 0.35),
            SHAPES,
        )
    ]
    tasks = [
        (c, p, i, spin, 0, "recorded-drop", None)
        for i, p in enumerate(params)
        for spin in (0.0, 1.0)
    ]
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        rows = list(pool.map(replay, tasks, chunksize=4))
    eligible = []
    with_loss = 0
    one_matches = 0
    for i, p in enumerate(params):
        pair = rows[2 * i : 2 * i + 2]
        vals = [r["fall_s"] for r in pair]
        lo, hi = pair[0]["observed_remaining_s"]
        with_loss += any(v is not None for v in vals)
        one_matches += any(v is not None and lo <= v <= hi for v in vals)
        if None in vals:
            continue
        mid = np.mean(vals)
        if lo - 0.5 <= mid <= hi + 0.5:
            eligible.append((i, abs(mid - (lo + hi) / 2)))
    selected = [i for i, _ in sorted(eligible, key=lambda v: v[1])]
    records = list(cases())
    tasks = [
        (
            str(i),
            params[i],
            n,
            q,
            xy,
            v,
            h if b is None else 2 * (float(b[1]) + 0.5) + 0.2,
            b,
            spin,
        )
        for i in selected
        for n, q, xy, v, h, b in records
        for spin in ((0, 1) if b is not None else (1,))
    ]
    with ProcessPoolExecutor(workers, initializer=fixed_init) as pool:
        checks = list(pool.map(fixed_run, tasks, chunksize=2))
    passed = []
    for i in selected:
        match = []
        for n, _, _, _, _, bounds in records:
            cell = [r for r in checks if r["model"] == str(i) and r["name"] == n]
            if bounds is None:
                match.append(all(r["held"] for r in cell))
            else:
                mid = np.median([r["duration_s"] for r in cell])
                match.append(
                    not any(r["held"] for r in cell)
                    and bounds[0] - 0.5 <= mid <= bounds[1] + 0.5
                )
        if all(match):
            passed.append(i)
    save(
        out / "driven-drop-contact.json",
        {
            "candidate_count": len(params),
            "any_fall": with_loss,
            "one_spin_in_interval": one_matches,
            "both_observed_median_within_tolerance": len(eligible),
            "checked_all_five": selected,
            "passing_all": passed,
            "parameters": params,
            "falls_s": [r["fall_s"] for r in rows],
            "fixed_checks": checks,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=14)
    args = p.parse_args()
    main(args.out, args.workers)
