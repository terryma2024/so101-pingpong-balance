"""Propagate independently observed pose differences into the separate tilt and wrist-stopped replays."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import fit_interior_tilt as replay
import numpy as np
from fit_outline_paths import calibrated
from right_side_paths import EARLY, GRADE
from settled_roll_study import write_rows
from train_camera_feedback import save


def main(out, workers):
    grades = json.loads((out / "relative-grade.json").read_bytes())
    fit = json.loads((out / "mixtures.json").read_bytes())
    models = fit["models"]
    scenarios = {}
    jobs = []
    keys = []
    # Isolate coordinate registration from the independent change in tilt.
    for mode in ("axes", "grade", "both"):
        positions = (
            {n: r["fits"][0]["xy_mm"] for n, r in grades.items()}
            if mode != "grade"
            else {}
        )
        rec = calibrated(out, positions)
        for n in (EARLY, GRADE):
            r = grades[n]
            offset = (
                np.array(r["fits"][0]["relative_grade_deg"])
                - r["encoder_grade_change_deg"]
            )
            if mode == "axes":
                offset *= 0
            for i, p in models.items():
                params = list(p)
                params[4:6] = (np.array(params[4:6]) + offset).tolist()
                for s in (0, 1):
                    keys.append((mode, n, i, s))
                    jobs.append((rec[n], params, s))
            scenarios[f"{mode}/{n}"] = {"record": rec[n], "delta_deg": offset.tolist()}
    with ProcessPoolExecutor(workers, initializer=replay.init) as pool:
        cpu = list(pool.map(replay.cpu, jobs, chunksize=3))
    replay.init()
    gpu = []
    for j in range(0, len(jobs), 72):
        gpu.extend(replay.gpu(jobs[j : j + 72]))
    rows = [
        {"mode": m, "record": n, "id": i, "spin": s, "cpu": x, "gpu": y}
        for (m, n, i, s), x, y in zip(keys, cpu, gpu, strict=True)
    ]
    results = {}
    for mode in ("axes", "grade", "both"):
        passed = {}
        for i in models:
            flags = fit["passed"][i].copy()
            for n in grades:
                lo, hi = scenarios[f"{mode}/{n}"]["record"]["bounds"]
                for b in ("cpu", "gpu"):
                    sub = [
                        r[b]
                        for r in rows
                        if r["mode"] == mode and r["record"] == n and r["id"] == i
                    ]
                    flags[n + "/" + b] = all(r["fell"] for r in sub) and bool(
                        lo - 0.5 <= np.mean([r["duration"] for r in sub]) <= hi + 0.5
                    )
            passed[i] = flags
        results[mode] = {
            "passed": passed,
            "accepted": [i for i, v in passed.items() if all(v.values())],
        }
    save(out / "relative-replay.json", {"modes": results, "scenarios": scenarios})
    write_rows(out / "relative-paths.jsonl.gz", rows)
    print({m: len(v["accepted"]) for m, v in results.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=18)
    a = p.parse_args()
    main(a.out, a.workers)
