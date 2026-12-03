"""Fit a common ruler-bounded surface to both observed loss windows; reserve contact/spin combinations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from check_tip_mobility import forecast, tip_scene
from fit_surveyed_tip import basis
from fit_wrist_response import load
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks
from train_return_axis import read

from sim.retention_surface import GRID, HALF, RELIEF, measured_profile, surface_height

FIT = ((0.04, 0), (0.06, 1))
RESERVE = ((0.04, 1), (0.06, 0))


def init():
    import check_tip_mobility

    check_tip_mobility.init()
    initialize({})


def roll(job):
    c, key, shape, mu, spin, poses = job
    track = forecast((c, key, shape, "low", mu, spin))
    scene = tip_scene(c, track, shape, poses, 2.5)
    release = evaluate((scene, {}, "fixed", "passive"))
    return dict(track, id=scene["id"], fall=release["time_s"])


def vector(shape):
    return np.r_[
        shape.get("center_offset_m", 0),
        shape.get("interior_tilt_m", [0, 0]),
        shape.get("local_relief_m", [0] * 9),
    ]


def shape(params):
    return {
        "center_offset_m": float(params[0]),
        "interior_tilt_m": params[1:3].tolist(),
        "local_relief_m": params[3:].tolist(),
    }


def score(rows, windows):
    by = {}
    for r in rows:
        lo, hi = windows[r["repeat"]]
        distance = max(0, lo - r["fall"], r["fall"] - hi)
        by.setdefault(r["key"], []).append((distance, r["rmse"]))
    ranks = {}
    for k, values in by.items():
        d = np.array([v[0] for v in values])
        e = [v[1] for v in values]
        # At ~100 mm/s, a 0.1 s error moves the ball about 10 mm.
        ranks[k] = (
            1e6 if None in e else float(100 * (max(d) + d.mean()) + max(e) + np.mean(e))
        )
    return ranks


def candidates(bank, ranks, rng, n):
    roots = sorted(ranks, key=ranks.get)[:16]
    x, y = np.meshgrid(*[np.linspace(-HALF, HALF, GRID)] * 2)
    physical = measured_profile("tip-low", x, y)[1]
    locations = np.array([-0.04, 0, 0.04])
    knots = basis(np.zeros(3), locations)[[0, 2]]
    inv = np.linalg.pinv(knots)
    _, _, vt = np.linalg.svd(knots, full_matrices=True)
    null = vt[2:].T
    functions = basis(x, y)
    result = {}
    while len(result) < n:
        u, v = [vector(bank[k]) for k in rng.choice(roots, 2)]
        w = rng.uniform(-0.25, 1.25)
        p = w * u + (1 - w) * v
        p[:3] += rng.normal(0, 0.00015, 3)
        p[0] = np.clip(p[0], -0.00048, 0.00048)
        current = surface_height(np.zeros(3), locations, 0, 0, 0, p[0], p[1:3], p[3:])
        aim = np.clip(current[[0, 2]] + rng.normal(0, 0.00022, 2), -0.00048, 0.00048)
        p[3:] += inv @ (aim - current[[0, 2]])
        direction = null @ rng.normal(size=7)
        p[3:] += (
            direction * rng.uniform(0, 0.0011) / np.abs(functions @ direction).max()
        )
        correction = surface_height(x, y, 0, 0, 0, p[0], p[1:3], p[3:])
        if (
            np.abs(physical + correction).max() >= RELIEF
            or np.abs(correction).max() > 0.0025
        ):
            continue
        check = surface_height(np.zeros(3), locations, 0, 0, 0, p[0], p[1:3], p[3:])
        assert np.abs(check).max() < 0.0005
        result[len(result)] = shape(p)
    return result


def main(out, workers):
    bank = read(out / "shapes.json")
    clips = {
        c["repeat"]: c
        for c in read(out.parent / "cross-profile6/clips.json")
        if c["measured_profile"] == "tip-low"
    }
    poses = read(out.parent / "position-opening6/loaded-poses.json")
    windows = {c["repeat"]: c["bracket_s"] for c in read(out / "tip-departures.json")}
    old = load(out / "forecasts.jsonl.gz")
    oldloss = load(out / "loss-cpu.jsonl.gz")
    rows = [
        dict(r, fall=s["time_s"])
        for r, s in zip(old, oldloss, strict=True)
        if (r["contact"][0], r["spin"]) in FIT
    ]
    rng = np.random.default_rng(461873)
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        for gen in range(3):
            new = {
                f"g{gen}-{i:03d}": v
                for i, v in candidates(bank, score(rows, windows), rng, 96).items()
            }
            bank.update(new)
            jobs = [
                (c, k, v, mu, spin, poses)
                for c in clips.values()
                for k, v in new.items()
                for mu, spin in FIT
            ]
            fresh = list(pool.map(roll, jobs, chunksize=2))
            rows.extend(fresh)
            write_rows(out / f"loss-refine-{gen}.jsonl.gz", fresh)
        ranks = score(rows, windows)
        top = sorted(ranks, key=ranks.get)[:8]
        save(out / "refined-surfaces.json", bank)
        save(
            out / "refinement-frozen.json",
            {
                "selected": top[0],
                "shortlist": top,
                "scores": {k: ranks[k] for k in top},
            },
        )
        reserved = list(
            pool.map(
                roll,
                [
                    (c, k, bank[k], mu, spin, poses)
                    for c in clips.values()
                    for k in top
                    for mu, spin in RESERVE
                ],
                chunksize=2,
            )
        )
    all_rows = [r for r in rows if r["key"] in top] + reserved
    write_rows(out / "loss-refined-tracks.jsonl.gz", all_rows)
    jobs = [
        (
            tip_scene(clips[r["repeat"]], r, bank[r["key"]], poses, 2.5),
            {},
            "fixed",
            "passive",
        )
        for r in all_rows
    ]
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=({},)) as pool:
        cpu = list(pool.map(evaluate, jobs))
    np.testing.assert_allclose(
        [r["fall"] for r in all_rows], [r["time_s"] for r in cpu], atol=1e-7
    )
    paired = gpu_checks(jobs, cpu, None, batch_size=32)
    write_rows(out / "loss-refined-paired.jsonl.gz", paired)
    stats = {}
    for key in top:
        stats[key] = {}
        for rep in (1, 2):
            lo, hi = windows[rep]
            sub = [
                (r, b)
                for r, b in zip(all_rows, paired, strict=True)
                if r["key"] == key and r["repeat"] == rep
            ]
            assert len(sub) == 4
            stats[key][rep] = [
                {
                    "mu": r["contact"][0],
                    "spin": r["spin"],
                    "reserved": (r["contact"][0], r["spin"]) in RESERVE,
                    "rmse": r["rmse"],
                    "cpu_s": r["fall"],
                    "gpu_s": b["gpu"]["time_s"],
                    "both_in_window": bool(
                        lo <= r["fall"] <= hi and lo <= b["gpu"]["time_s"] <= hi
                    ),
                }
                for r, b in sub
            ]
    save(out / "loss-refined-check.json", stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=22)
    a = p.parse_args()
    main(a.out, a.workers)
