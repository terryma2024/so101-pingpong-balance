"""Interpolate surfaces within the surveyed envelope; check actual paths and all seven timings."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from check_spin_physics import cpu as angular_cpu
from check_spin_physics import gpu as angular_gpu
from fit_interior_tilt import DIAGONAL, LIFTED, RIGHT, SIDE, cpu, gpu, init, records
from fit_printed_relief import qualify
from settled_roll_study import write_rows
from train_camera_feedback import save


def main(out, workers):
    search = json.loads((out / "relief-fit.json").read_bytes())
    slow = json.loads((out / "breakaway-fit.json").read_bytes())
    initial = json.loads((out / "launch.json").read_bytes())
    spin = initial["omega"]["print"]
    rec = records()
    quiet = [n for n in rec if "quiet_s" in rec[n]]
    shots = [
        (n, s)
        for n in (RIGHT, LIFTED, DIAGONAL, SIDE)
        for s in ([spin] if n == LIFTED else [0, 1])
    ]
    donors = sorted(
        (i for i in search["scores"] if i != "0-000"),
        key=lambda i: search["scores"][i]["cells"][1]["loss"],
    )[:10]
    bases = ["151/0/0", slow["accepted"][0]]
    params = {}
    for i in donors:
        for b in bases:
            base = np.array(
                slow["models"][b]
                if b in slow["models"]
                else search["models"][b] + [0] * 9
            )
            for mix in (0.35, 0.55, 0.70, 0.82, 0.92, 1.0):
                for resistance in (0.0014, 0.002):
                    p = base * (1 - mix) + np.array(search["models"][i]) * mix
                    p[2:4] = [resistance, 0.002]
                    params[f"{i}|{b}|{mix}|{resistance}"] = p.tolist()

    def tasks(ids, items):
        return [(rec[n], params[i], s) for i in ids for n, s in items]

    def keyed(ids, items, rows):
        return [
            {"id": i, "record": n, "spin": s, "cpu": row}
            for (i, n, s), row in zip(
                ((i, n, s) for i in ids for n, s in items), rows, strict=True
            )
        ]

    with ProcessPoolExecutor(workers, initializer=init) as pool:
        still = keyed(
            params,
            [(n, 1) for n in quiet],
            pool.map(cpu, tasks(params, [(n, 1) for n in quiet]), chunksize=3),
        )
        ok = [
            i
            for i in params
            if all(not r["cpu"]["fell"] for r in still if r["id"] == i)
        ]
        moving = keyed(ok, shots, pool.map(cpu, tasks(ok, shots), chunksize=4))

    def cpu_pass(i):
        for n in (RIGHT, LIFTED, DIAGONAL, SIDE):
            lo, hi = rec[n]["bounds"]
            sub = [r["cpu"] for r in moving if r["id"] == i and r["record"] == n]
            if (
                not all(x["fell"] for x in sub)
                or not lo - 0.5 <= np.mean([x["duration"] for x in sub]) <= hi + 0.5
            ):
                return False
        return True

    eligible = [i for i in ok if cpu_pass(i)]

    def rank(i, backend):
        cells = [
            r[backend]["rmse"]
            for r in moving
            if r["id"] == i and r["spin"] != 0 and r["record"] in (LIFTED, RIGHT)
        ]
        return max(cells) + 0.5 * sum(cells)

    ranked = sorted(eligible, key=lambda i: rank(i, "cpu"))
    # Candidates differing only in static resistance or the interpolation endpoint
    # need not consume all GPU slots. Select distinct moving surfaces first.
    chosen = []
    seen = set()
    for i in ranked:
        shape = tuple(np.round(params[i][4:], 10))
        if shape not in seen and len(chosen) < 28:
            chosen.append(i)
            seen.add(shape)
    init()
    for series in (still, moving):
        check = [r for r in series if r["id"] in chosen]
        for j in range(0, len(check), 64):
            batch = check[j : j + 64]
            rows = gpu([(rec[r["record"]], params[r["id"]], r["spin"]) for r in batch])
            for r, x in zip(batch, rows, strict=True):
                r["gpu"] = x
    tests = qualify(chosen, rec, moving, still)
    accepted = sorted(
        (i for i in chosen if all(tests[i].values())),
        key=lambda i: max(rank(i, "cpu"), rank(i, "gpu")),
    )
    save(
        out / "refinement.json",
        {
            "models": params,
            "cpu_quiet": ok,
            "cpu_pass": ranked,
            "gpu_checked": chosen,
            "pass": tests,
            "accepted": accepted,
        },
    )
    write_rows(out / "refine-paths.jsonl.gz", moving)
    write_rows(out / "refine-quiet.jsonl.gz", still)
    if accepted:
        jobs = tasks(accepted[:3], [(LIFTED, spin)])
        with ProcessPoolExecutor(workers, initializer=init) as pool:
            a = list(pool.map(angular_cpu, jobs))
        init()
        b = angular_gpu(jobs)
        write_rows(
            out / "refine-spin.jsonl.gz",
            [
                {"model": i, "cpu": x, "gpu": y}
                for i, x, y in zip(accepted[:3], a, b, strict=True)
            ],
        )
    print(len(params), len(ok), len(eligible), len(chosen), accepted[:4], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=22)
    a = p.parse_args()
    main(a.out, a.workers)
