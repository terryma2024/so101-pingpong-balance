"""Fit archived pushed-ball trajectories in coordinates recovered from the measured fan rim."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fit_interior_tilt import DIAGONAL, LIFTED, RIGHT, SIDE, collect, cpu, init, records
from fit_printed_relief import qualify
from right_side_paths import EARLY, GRADE
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_empty_level import PRIOR

from sim.retention_surface import HALF, surface_height

PREVIOUS = PRIOR.parent / "right-takeover6"
TRACKS = (RIGHT, EARLY, GRADE)


def calibrated(out, positions=None):
    fit = json.loads((out / "outline-fit.json").read_bytes())
    side = json.loads((PREVIOUS / "side-paths.json").read_bytes())
    old = json.loads((PREVIOUS / "independent-physics.json").read_bytes())
    rec = records() | old["records"]
    for n in TRACKS:
        src = side["records"][n]
        xy = np.array(
            positions[n]
            if positions and n in positions
            else fit["records"][n][str(fit["focal_px"])]["xy_mm"]
        )
        t = np.array([r["t"] for r in src["rows"]])
        # Only side frames confirmed hand-clear (or wrist-stable) enter the prefix.
        # Both exposure and fall brackets use the same archived side-camera clock.
        now = t[2]
        v = np.polyfit(t[:3] - now, xy[:3], 1)[0]
        clock = t[3:] - now - 0.04
        bounds = np.array(src["fall_receipt_s"]) - now - 0.04
        rec[n] = {
            "q": rec[n]["q"],
            "pos": (xy[2] + 0.04 * v).tolist(),
            "v": v.tolist(),
            "times": clock.tolist(),
            "xy": xy[3:].tolist(),
            "bounds": bounds.tolist(),
            "horizon": float(bounds[-1] + 1.5),
            "prefix_frames": [r["i"] for r in src["rows"][:3]],
        }
    return rec


def check_models(rec, models, check, omega, workers):
    manifest = [
        (i, n, s)
        for i in check
        for n in (RIGHT, EARLY, GRADE, LIFTED, SIDE, DIAGONAL)
        for s in ([omega] if n == LIFTED else [0, 1])
    ]
    full = collect(manifest, rec, models, workers)
    quiet = collect(
        [(i, n, 1) for i in check for n, r in rec.items() if "quiet_s" in r],
        rec,
        models,
        workers,
    )
    passed = qualify(check, rec, full, quiet)
    metrics = {}
    for i in check:
        m = {}
        for n in TRACKS:
            lo, hi = rec[n]["bounds"]
            for b in ("cpu", "gpu"):
                rr = [r[b] for r in full if r["id"] == i and r["record"] == n]
                duration = float(np.mean([r["duration"] for r in rr]))
                passed[i][n + "/" + b] = (
                    all(r["fell"] for r in rr) and lo - 0.5 <= duration <= hi + 0.5
                )
                m[n + "/" + b] = [duration, rr[-1]["rmse"], rr[-1]["peak_x"][0]]
        metrics[i] = m
    return passed, metrics, full, quiet


def main(out, workers):
    rec = calibrated(out)
    save(out / "records.json", rec)
    omega = json.loads((PRIOR.parent / "printed-spin6/launch.json").read_bytes())[
        "omega"
    ]["print"]
    base = json.loads((PREVIOUS / "three-fit.json").read_bytes())
    seed = 426181
    rng = np.random.default_rng(seed)
    models = {i: base["models"][i] for i in base["check"]}
    # Keep the hand push and wrist-stopped roll as the metric training tracks. The
    # pitch-driven track constrains the old camera frame; do not extrapolate its mapping.
    train = [(RIGHT, 1), (EARLY, 1), (LIFTED, omega)]
    scores = {}
    grid = np.meshgrid(*([np.linspace(-HALF, HALF, 41)] * 2))
    shapes = np.stack(
        [surface_height(*grid, 0, 0, 0, local_relief=v).ravel() for v in np.eye(9)]
    )
    perturb = np.array(
        [
            0,
            0.00003,
            0.00017,
            0.00017,
            0.14,
            0.15,
            0.00006,
            0.1,
            0.07,
            0,
            0.000045,
            0.00006,
            *([0.00013] * 9),
        ]
    )
    parents = list(models)
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        for g in range(7):
            if g == 0:
                ids = list(models)
            else:
                ids = []
                for j in range(144):
                    a, b = [np.array(models[k]) for k in rng.choice(parents, 2)]
                    w = rng.uniform()
                    p = (
                        w * a
                        + (1 - w) * b
                        + rng.normal(size=len(a)) * perturb * max(0.48, 0.85 ** (g - 1))
                    )
                    p[:9] = np.clip(
                        p[:9],
                        [
                            0.08,
                            0.00005,
                            0.00065,
                            0.0007,
                            -0.95,
                            -0.95,
                            0.0002,
                            0.4,
                            0.72,
                        ],
                        [0.08, 0.0004, 0.002, 0.0021, 0.95, 0.95, 0.0005, 1.1, 1.15],
                    )
                    p[9] = 0
                    p[10:12] = np.clip(p[10:12], -0.00032, 0.00032)
                    p[12:] *= min(
                        1, 0.0005 / max(1e-12, np.max(np.abs(p[12:] @ shapes)))
                    )
                    label = f"new-{g}-{j}"
                    models[label] = p.tolist()
                    ids.append(label)
            jobs = [(rec[n], models[i], spin) for i in ids for n, spin in train]
            rows = list(pool.map(cpu, jobs, chunksize=4))
            for i, start in zip(ids, range(0, len(rows), len(train)), strict=True):
                losses = []
                for (n, _), r in zip(
                    train, rows[start : start + len(train)], strict=True
                ):
                    lo, hi = rec[n]["bounds"]
                    late = max(lo - r["duration"], 0, r["duration"] - hi)
                    dx = abs(r["peak_x"][0] - max(x for x, y in rec[n]["xy"]))
                    losses.append(
                        r["rmse"] + 0.35 * dx + 10 * late + 12 * (not r["fell"])
                    )
                scores[i] = losses
            parents = sorted(scores, key=lambda i: max(scores[i]) + np.mean(scores[i]))[
                :16
            ]
    order = sorted(scores, key=lambda i: max(scores[i]) + np.mean(scores[i]))
    check = list(
        dict.fromkeys(
            [
                *order[:22],
                *sorted(scores, key=lambda i: sum(scores[i][:2]))[:12],
                *sorted(scores, key=lambda i: scores[i][0])[:8],
                *base["accepted"],
            ]
        )
    )
    passed, metrics, full, quiet = check_models(rec, models, check, omega, workers)
    accepted = [i for i in check if all(passed[i].values())]
    save(
        out / "physics.json",
        {
            "seed": seed,
            "models": {i: models[i] for i in check},
            "searched": len(models),
            "scores": scores,
            "check": check,
            "passed": passed,
            "accepted": accepted,
            "metrics": metrics,
        },
    )
    write_rows(out / "paths.jsonl.gz", full)
    write_rows(out / "quiet.jsonl.gz", quiet)
    print("accepted", accepted, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=20)
    a = p.parse_args()
    main(a.out, a.workers)
