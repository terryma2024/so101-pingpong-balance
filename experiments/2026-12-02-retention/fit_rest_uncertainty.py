"""Fit shared contact and small grade changes across side and wrist resting-position estimates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import check_moving_paths as replay
import check_return_corridors as prev
import numpy as np
from check_excursion_lobe import LIFTED, archive_rows
from check_return_momentum import init as install
from fit_rest_return import EARLY, MOVING, metrics, prepare
from fit_rest_return import PRIOR as ARCHIVE
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_guard_approach import CROSS, PRIOR
from train_return_axis import read

METHODS = ("old-early", "wrist-early")


def init(out):
    global CORE, PATCH, XY
    CORE = install(CROSS, PRIOR, "terminal")
    PATCH = prev.PATCH.copy()
    XY = {n: r["centres"] for n, r in read(out / "rest-centres.json").items()}


def physics(p):
    roll, start, speed, right, tip, x, y, factor = p
    core = CORE.copy()
    core[1:4] = (np.array(core[1:4]) * np.exp([roll, start, speed])).tolist()
    core[4] += right
    core[5] += tip
    patch = PATCH.copy()
    patch[0] += x
    patch[1] += y
    patch[4] *= np.exp(factor)
    return core, patch


def jobs(p, methods=METHODS):
    core, patch = physics(p)
    return [
        (
            dict(c, position=XY[n][method]),
            core,
            method,
            0,
            dict(r, pos=XY[n][method], slip_patch=patch),
        )
        for n, (c, r) in prev.TRACK.items()
        for method in methods
    ]


def event(v, n, r):
    if n == EARLY:
        lo, hi = r["bounds"]
        return max(0, lo - v["duration"], v["duration"] - hi) if v["fell"] else 2
    return int(v["fell"]) + max(0, r["horizon"] - v["duration"])


def compact(v, j):
    return {
        "name": j[0]["name"],
        "method": j[2],
        "fell": v["fell"],
        "duration": v["duration"],
        "miss_s": event(v, j[0]["name"], j[-1]),
        "late_mm": metrics(v, j[-1])["late"],
    }


def rank(cells):
    loss = np.array([min(r["miss_s"], 2) * 35 + r["late_mm"] for r in cells])
    hits = sum(r["miss_s"] == 0 for r in cells)
    return (-hits, float(np.mean(loss) + 0.45 * max(loss)))


def cpu(p):
    return [compact(replay.cpu(j, prepare), j) for j in jobs(p)]


def main(out, workers):
    rng = np.random.default_rng(281891)
    scale = np.array([0.055, 0.13, 0.14, 0.044, 0.054, 1.8, 1.8, 0.09])
    pop = np.vstack(
        [
            np.zeros(8),
            rng.uniform(-1, 1, (179, 8)) * scale,
            rng.uniform(-0.20, 0.20, (120, 8)) * scale,
        ]
    )
    with ProcessPoolExecutor(workers, initializer=init, initargs=(out,)) as pool:
        cp = list(pool.map(cpu, pop, chunksize=3))
        elite = sorted(range(len(cp)), key=lambda i: rank(cp[i]))[:15]
        extra = pop[rng.choice(elite, 112)] + rng.normal(size=(112, 8)) * scale * 0.12
        cp.extend(pool.map(cpu, extra, chunksize=3))
    pop = np.vstack([pop, extra])
    order = sorted(range(len(cp)), key=lambda i: rank(cp[i]))
    shortlist = list(dict.fromkeys([0, *order[:80], *order[80::7]]))
    init(out)
    paired = {}
    for start in range(0, len(shortlist), 6):
        ids = shortlist[start : start + 6]
        batch = [j for i in ids for j in jobs(pop[i])]
        gpu = replay.gpu(batch, prepare)
        count = 2 * len(METHODS)
        for k, i in enumerate(ids):
            part = slice(k * count, (k + 1) * count)
            paired[i] = [
                {"cpu": c, "gpu": compact(b, j)}
                for c, b, j in zip(cp[i], gpu[part], batch[part], strict=True)
            ]

    def both(rows):
        return [r[e] for r in rows for e in ("cpu", "gpu")]

    order = sorted(shortlist, key=lambda i: rank(both(paired[i])))
    keep = list(dict.fromkeys([0, *order[:6]]))
    repeat = {}
    saved = []
    for i in keep:
        js = jobs(pop[i])
        rr = []
        for j, b in zip(js, replay.gpu(js, prepare), strict=True):
            a = replay.cpu(j, prepare)
            rr.append({"cpu": compact(a, j), "gpu": compact(b, j)})
        repeat[i] = rr
    # Retain the solution to both original recordings in both batch layouts.
    eligible = [
        i
        for i in keep
        if all(
            v["miss_s"] == 0
            for r in (paired[i], repeat[i])
            for v in both(r)
            if v["method"] == "old-early"
        )
    ]
    best = min(
        eligible or [0], key=lambda i: max(rank(both(paired[i])), rank(both(repeat[i])))
    )
    for i in dict.fromkeys([0, best]):
        js = jobs(pop[i], tuple(next(iter(XY.values()))))
        for j, b in zip(js, replay.gpu(js, prepare), strict=True):
            a = replay.cpu(j, prepare)
            for v in (a, b):
                v.update(compact(v, j))
            saved.append(
                {"id": i, "name": j[0]["name"], "method": j[2], "cpu": a, "gpu": b}
            )
    core, patch = physics(pop[best])
    rec = read(ARCHIVE / "observed-grade-records.json")
    spin = read(MOVING.parent / "rest-roll6/ink-audit.json")[LIFTED][
        "all_pairs_omega_local"
    ]
    gates, hist = archive_rows(
        {n: dict(r, slip_patch=patch) for n, r in rec.items()}, core, spin
    )
    save(
        out / "uncertainty-fit.json",
        {
            "seed": 281891,
            "training_methods": METHODS,
            "params": pop.tolist(),
            "paired": shortlist,
            "rechecked": keep,
            "eligible": eligible,
            "selected": best,
            "core": core,
            "patch": patch,
            "archive": gates,
        },
    )
    write_rows(
        out / "uncertainty-cpu.jsonl.gz",
        [{"id": i, "rows": r} for i, r in enumerate(cp)],
    )
    write_rows(
        out / "uncertainty-paired.jsonl.gz",
        [
            {"id": i, "batch": tag, "rows": r}
            for tag, d in (("screen", paired), ("repeat", repeat))
            for i, r in d.items()
        ],
    )
    write_rows(out / "uncertainty-paths.jsonl.gz", saved)
    write_rows(out / "uncertainty-archive.jsonl.gz", hist)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=18)
    a = p.parse_args()
    main(a.out, a.workers)
