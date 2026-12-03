"""Use finite differences of the two wrist paths to refine time-qualified surveyed surfaces."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from check_tip_mobility import tip_scene
from refine_tip_departures import FIT, RESERVE, init, roll, shape, vector
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks
from train_return_axis import read

from sim.retention_surface import GRID, HALF, RELIEF, measured_profile, surface_height


def signal(rows, clips, limits):
    residual = []
    for rep in (1, 2):
        c = clips[rep]
        t = np.array(c["time_s"])[2:]
        xy = np.array(c["xy_mm"])[2:]
        lo, hi = limits[rep]
        # Four time fractions give both short and long clips the same weight.
        stamps = t[0] + np.array([0.25, 0.5, 0.75, 1]) * (t[-1] - t[0])
        block = []
        for r in rows:
            if r["repeat"] != rep:
                continue
            if r["rmse"] is None:
                return None
            pred = np.array(r["positions"])[2:]
            err = (pred - pred[0]) - (xy - xy[0])
            coords = np.stack([np.interp(stamps, t, z) for z in err.T], axis=1).ravel()
            block.append(
                np.r_[
                    coords,
                    160 * (r["fall"] - np.clip(r["fall"], lo + 0.025, hi - 0.025)),
                ]
            )
        residual.extend(np.mean(block, axis=0))
    return np.array(residual)


def constraints(p):
    a = np.linspace(-HALF, HALF, GRID)
    x, y = np.meshgrid(a, a)
    correction = surface_height(x, y, 0, 0, 0, p[0], p[1:3], p[3:])
    h = measured_profile("tip-low", x, y)[1] + correction
    anchors = surface_height(
        np.zeros(3), np.array([-0.04, 0, 0.04]), 0, 0, 0, p[0], p[1:3], p[3:]
    )
    return (
        np.abs(anchors).max() <= 0.0005
        and np.abs(correction).max() <= 0.0025
        and np.abs(h).max() < RELIEF
    )


def directions():
    a = np.linspace(-HALF, HALF, GRID)
    x, y = np.meshgrid(a, a)
    raw = np.eye(12)
    # Orthogonalize by height rather than the sizes of the Gaussian coefficients.
    H = np.stack(
        [surface_height(x, y, 0, 0, 0, p[0], p[1:3], p[3:]).ravel() for p in raw],
        axis=1,
    )
    _, s, vt = np.linalg.svd(H, full_matrices=False)
    d = vt / s[:, None]
    return d * (0.00010 / np.max(np.abs(H @ d.T), axis=0))[:, None]


def main(out, workers):
    clips = {
        c["repeat"]: c
        for c in read(out.parent / "cross-profile6/clips.json")
        if c["measured_profile"] == "tip-low"
    }
    limits = {c["repeat"]: c["bracket_s"] for c in read(out / "tip-departures.json")}
    poses = read(out.parent / "position-opening6/loaded-poses.json")
    surfaces = read(out / "refined-surfaces.json")
    valid = read(out / "loss-refined-check.json")
    roots = sorted(
        (
            k
            for k, rr in valid.items()
            if all(v["both_in_window"] for vs in rr.values() for v in vs)
        ),
        key=lambda k: sum(
            v["rmse"] for vs in valid[k].values() for v in vs if not v["reserved"]
        ),
    )
    # Roots were time-qualified with both backends. New finite differences use native MuJoCo and FIT only.
    bank = {k: surfaces[k] for k in roots[:2]}
    all_rows = []
    winners = {}
    ds = directions()
    with ProcessPoolExecutor(workers, initializer=init) as pool:

        def simulate(candidates, settings=FIT):
            fresh = list(
                pool.map(
                    roll,
                    [
                        (c, k, sh, mu, spin, poses)
                        for k, sh in candidates.items()
                        for c in clips.values()
                        for mu, spin in settings
                    ],
                    chunksize=2,
                )
            )
            all_rows.extend(fresh)
            return {
                k: signal([r for r in fresh if r["key"] == k], clips, limits)
                for k in candidates
            }

        for root in roots[:2]:
            point = vector(bank[root])
            current = simulate({root: bank[root]})[root]
            best = root
            for gen in range(4):
                probes = {}
                offsets = {}
                for j, d in enumerate(ds):
                    for sign in (1, -1):
                        for fraction in (1, 0.5, 0.2):
                            step = d * sign * fraction
                            if constraints(point + step):
                                k = f"{root}-d{gen}-{j}-{sign}"
                                probes[k] = shape(point + step)
                                offsets[k] = (j, sign * fraction)
                                break
                vs = simulate(probes)
                J = np.zeros((len(current), len(ds)))
                count = np.zeros(len(ds))
                for k, v in vs.items():
                    if v is not None:
                        j, f = offsets[k]
                        J[:, j] += (v - current) / f
                        count[j] += 1
                J /= np.maximum(count, 1)
                proposed = {}
                for ridge in (0.5, 2, 8, 32):
                    step = np.linalg.solve(
                        J.T @ J + ridge * np.eye(len(ds)), -J.T @ current
                    )
                    for alpha in (0.25, 0.5, 1, 2):
                        new = point + (alpha * step) @ ds
                        if constraints(new):
                            proposed[f"{root}-s{gen}-{ridge}-{alpha}"] = shape(new)
                if not proposed:
                    break
                bank.update(proposed)
                vs = simulate(proposed)
                better = {
                    k: v
                    for k, v in vs.items()
                    if v is not None and np.linalg.norm(v) < np.linalg.norm(current)
                }
                if not better:
                    break
                best = min(better, key=lambda k: np.linalg.norm(better[k]))
                point = vector(bank[best])
                current = better[best]
            winners[root] = best
        save(
            out / "path-direction-frozen.json",
            {k: {"key": v, "geometry": bank[v]} for k, v in winners.items()},
        )
        # Include all four friction/spin cases in the final backend comparison.
        simulate({k: bank[k] for k in winners.values()}, RESERVE)
    write_rows(out / "path-direction-training.jsonl.gz", all_rows)
    final = [r for r in all_rows if r["key"] in winners.values()]
    assert len(final) == 8 * len(set(winners.values()))
    jobs = [
        (
            tip_scene(clips[r["repeat"]], r, bank[r["key"]], poses, 2.5),
            {},
            "fixed",
            "passive",
        )
        for r in final
    ]
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=({},)) as pool:
        checked = list(pool.map(evaluate, jobs))
    paired = gpu_checks(jobs, checked, None, batch_size=32)
    write_rows(
        out / "path-direction-verified.jsonl.gz",
        [
            dict(
                r,
                gpu_s=b["gpu"]["time_s"],
                both_in_window=all(
                    limits[r["repeat"]][0] <= v <= limits[r["repeat"]][1]
                    for v in (r["fall"], b["gpu"]["time_s"])
                ),
            )
            for r, b in zip(final, paired, strict=True)
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=18)
    a = p.parse_args()
    main(a.out, a.workers)
