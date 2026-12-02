"""Combine recorded central roll dynamics with candidate right-lobe relief and replay from rest."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import check_moving_paths as replay
import fit_interior_tilt as still
import numpy as np
from check_outline_rim import RimEnv
from fit_central_resistance import rank, score
from fit_outline_paths import DIAGONAL, LIFTED, SIDE, TRACKS, qualify
from fit_rest_return import MOVING, PRIOR, metrics, prepare, records
from settled_roll_study import write_rows
from train_camera_feedback import save


def evaluate(item, gpu=False):
    profile, jobs = item
    still.ENV = RimEnv(0, None, profile)
    rows = replay.gpu(jobs, prepare) if gpu else [replay.cpu(j, prepare) for j in jobs]
    for j, r in zip(jobs, rows, strict=True):
        r["segments"] = metrics(r, j[-1])
        r["score"] = score(j, r)
    return rows


def archive(out, core, profile):
    rec = json.loads((PRIOR / "observed-grade-records.json").read_bytes())
    spin = json.loads((out / "ink-audit.json").read_bytes())[LIFTED][
        "all_pairs_omega_local"
    ]
    still.ENV = RimEnv(0, None, profile)
    gates, rows = archive_rows(rec, core, spin)
    write_rows(out / "lobe-archive.jsonl.gz", rows)
    return gates


def archive_rows(rec, core, spin):
    full = []
    quiet = []
    for group in ("roll", "quiet"):
        keys = (
            [*TRACKS, LIFTED, SIDE, DIAGONAL]
            if group == "roll"
            else [n for n, r in rec.items() if "quiet_s" in r]
        )
        jj = [
            (n, s)
            for n in keys
            for s in ([spin] if n == LIFTED else ([0, 1] if group == "roll" else [1]))
        ]
        tasks = [(rec[n], core, s) for n, s in jj]
        a = [still.cpu(x) for x in tasks]
        b = still.gpu(tasks)
        (full if group == "roll" else quiet).extend(
            {"id": "chosen", "record": n, "spin": s, "cpu": x, "gpu": y}
            for (n, s), x, y in zip(jj, a, b, strict=True)
        )
    gates = qualify(["chosen"], rec, full, quiet)["chosen"]
    for n in TRACKS:
        lo, hi = rec[n]["bounds"]
        for b in ("cpu", "gpu"):
            rs = [r[b] for r in full if r["record"] == n]
            gates[n + "/" + b] = (
                all(r["fell"] for r in rs)
                and lo - 0.5 <= np.mean([r["duration"] for r in rs]) <= hi + 0.5
            )
    return {k: bool(v) for k, v in gates.items()}, full + quiet


def main(out, workers):
    fit = json.loads((out / "excursion-fit.json").read_bytes())
    lobe = json.loads((MOVING / "lobe-fit.json").read_bytes())
    profiles = lobe["profiles"]
    tracks = records()
    core = fit["models"][fit["selected"]]
    jj = [(c, core, "joint-fit", 0, r) for c, r in tracks.values()]
    with ProcessPoolExecutor(workers) as pool:
        cp = dict(
            zip(
                profiles,
                pool.map(evaluate, [(p, jj) for p in profiles.values()]),
                strict=True,
            )
        )
    ranks = {k: rank([r["score"] for r in rows]) for k, rows in cp.items()}
    ids = list(
        dict.fromkeys(
            ["legacy", "flat", lobe["selected"], *sorted(ranks, key=ranks.get)[:8]]
        )
    )
    rows = []
    dual = {}
    for k in ids:
        gp = evaluate((profiles[k], jj), True)
        dual[k] = rank([r["score"] for r in cp[k] + gp])
        rows.extend(
            {"shape": k, "name": j[0]["name"], "cpu": a, "gpu": b}
            for j, a, b in zip(jj, cp[k], gp, strict=True)
        )
    selected = min(dual, key=dual.get)
    write_rows(out / "lobe-from-rest.jsonl.gz", rows)
    gates = archive(out, core, profiles[selected])
    save(
        out / "lobe-from-rest.json",
        {
            "core": fit["selected"],
            "cpu": ranks,
            "dual": dual,
            "selected": selected,
            "profile": profiles[selected],
            "archive": gates,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", default=12, type=int)
    a = p.parse_args()
    main(a.out, a.workers)
