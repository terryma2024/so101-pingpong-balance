"""Fit the surveyed tip surface to the two recorded releases under both optical launch reconstructions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from check_table_optical_transfer import geometry
from fit_table_pair import forecast, optical_record, scene
from refine_tip_departures import FIT, RESERVE, candidates
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks
from train_return_axis import read


def sources(out):
    raw, table, tips = geometry(out)
    side = read(out / "side-paths.json")
    records = {}
    for k, rec in raw.items():
        r = side[k]
        records[k + "@wrist"] = dict(rec, time=r["wrist_t"], xy=r["wrist_xy"])
        records[k + "@side"] = optical_record(rec, r, "400/0")
    return records, table, tips


def cost(rows):
    if any(r["rmse"] is None for r in rows):
        return 1e6
    delays = [
        max(0, r["window"][0] + 0.02 - r["fall"], r["fall"] - r["window"][1] + 0.02)
        for r in rows
    ]
    errors = [
        np.mean([r["rmse"] for r in rows if r["index"] == k])
        for k in dict.fromkeys(r["index"] for r in rows)
    ]
    return float(
        180 * (max(delays) + np.mean(delays)) + max(errors) + 0.5 * np.mean(errors)
    )


def main(out, workers):
    origins, table, bank = sources(out)
    recs = {k: v for k, v in origins.items() if k.startswith("tip")}
    rng = np.random.default_rng(798793)
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=({},)) as pool:

        def run(keys, params, rec):
            return list(
                pool.map(
                    forecast,
                    [
                        (d, index, k, bank[k], mu, spin)
                        for k in keys
                        for index, d in rec.items()
                        for mu, spin in params
                    ],
                    chunksize=3,
                )
            )

        rows = run(bank, FIT, recs)
        ranks = {k: cost([r for r in rows if r["key"] == k]) for k in bank}
        for gen in range(4):
            new = {
                f"joint-{gen}-{j:03d}": p
                for j, p in candidates(bank, ranks, rng, 96).items()
            }
            bank.update(new)
            rr = run(new, FIT, recs)
            rows.extend(rr)
            ranks.update({k: cost([r for r in rr if r["key"] == k]) for k in new})
        write_rows(out / "joint-tip-search.jsonl.gz", rows)
        short = sorted(bank, key=ranks.get)[:8]
        save(out / "joint-tip-frozen.json", {k: bank[k] for k in short})
        verify = [r for r in rows if r["key"] in short] + run(short, RESERVE, recs)
        # Cross the side-fitted table shapes back to the original wrist trajectory.
        bank.update(table)
        table_recs = {
            k: v
            for k, v in origins.items()
            if k.startswith("table") and k.endswith("wrist")
        }
        verify += run(
            [k for k in table if k.startswith(("s", "prior-"))],
            (*FIT, *RESERVE),
            table_recs,
        )
        w = [
            (
                scene(
                    origins[r["index"]],
                    r["index"],
                    r["key"],
                    bank[r["key"]],
                    r["mu"],
                    r["spin"],
                    r["v"],
                    3,
                ),
                {},
                "fixed",
                "passive",
            )
            for r in verify
        ]
        cpu = list(pool.map(evaluate, w, chunksize=3))
    paired = gpu_checks(w, cpu, None, batch_size=48)
    result = []
    for r, s in zip(verify, paired, strict=True):
        lo, hi = r["window"]
        result.append(
            dict(
                r,
                gpu_s=s["gpu"]["time_s"],
                in_window=all(lo <= v <= hi for v in (r["fall"], s["gpu"]["time_s"])),
            )
        )
    write_rows(out / "joint-physics-verified.jsonl.gz", result)
    print({k: sum(r["in_window"] for r in result if r["key"] == k) for k in short})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=22)
    a = p.parse_args()
    main(a.out, a.workers)
