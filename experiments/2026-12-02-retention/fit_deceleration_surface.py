"""Infer an effective outer-lobe height from changes in recorded rolling velocity and test the compiled fan."""

import argparse
import json
from functools import partial
from pathlib import Path

import check_moving_paths as replay
import fit_interior_tilt as still
import numpy as np
from check_outline_rim import RimEnv
from fit_outline_paths import RIGHT
from fit_rest_return import EARLY, MOVING, PRIOR, STEP, metrics, prepare, records
from settled_roll_study import write_rows
from train_camera_feedback import save

from sim import fan_tray

GRAVITY = 9810.0
INERTIA = 1 + 2 / 3


def basis(xy):
    x, y = np.asarray(xy).T
    # Millimetre coefficients. Position and slope vanish at the central square and the two azimuthal joins.
    d = np.maximum(0, x - 60) / 30
    blend = np.minimum(d * 5, 1)
    blend = blend * (2 - blend)
    window = np.cos(2 * np.arctan2(y, x)) ** 2 * blend * d * (x > abs(y))
    yy = (y - 14) / 24
    return window[..., None] * np.stack(
        [
            np.ones_like(x),
            (x - 80) / 26,
            yy,
            yy**2,
            np.exp(-(((x - 82) / 13) ** 2) - ((y - 17) / 14) ** 2),
        ],
        axis=-1,
    )


def height(xy, coef):
    return float(basis(np.asarray(xy) * 1000) @ coef) / 1000


def slope(xy):
    return np.stack(
        [(basis(xy + axis * 0.1) - basis(xy - axis * 0.1)) / 0.2 for axis in np.eye(2)],
        axis=1,
    )


def smooth(t, xy, at, span):
    # Estimate velocity at each end of a window with a local quadratic fit.
    use = abs(t - at) <= span
    if use.sum() < 4:
        return None
    a = np.polyfit(t[use] - at, xy[use], 2)
    return a[2], a[1]


def windows(t, xy, grade, rolling, span):
    examples = []
    for start in np.arange(t[0] + span, t[-1] - span - 0.30, 0.15):
        grid = np.linspace(start, start + 0.30, 5)
        local = [smooth(t, xy, v, span) for v in grid]
        if any(s is None for s in local):
            continue
        pos = np.stack([s[0] for s in local])
        vel = np.stack([s[1] for s in local])
        speed = np.linalg.norm(vel, axis=1)
        if (
            np.min(pos[:, 0]) < 59
            or np.max(abs(pos[:, 1]) - pos[:, 0]) > 0
            or speed.min() < 7
        ):
            continue
        weight = np.array([0.125, 0.25, 0.25, 0.25, 0.125])
        target = (
            -(vel[-1] - vel[0]) / 0.30 * (INERTIA / GRAVITY)
            - np.sin(np.deg2rad(grade))
            - rolling / 0.02 * (weight @ (vel / speed[:, None]))
        )
        design = np.einsum("i,ijk->jk", weight, slope(pos))
        examples.append(
            {
                "start": float(start),
                "xy": pos[2].tolist(),
                "design": design.tolist(),
                "target": target.tolist(),
            }
        )
    return examples


def solve(examples, penalty):
    a = np.vstack([r["design"] for r in examples])
    y = np.concatenate([r["target"] for r in examples])
    coef = np.linalg.solve(a.T @ a + np.eye(a.shape[1]) * penalty**2, a.T @ y)
    # Bound all compiled vertex heights; never amplify a weakly observed mode outside the observations.
    angles = np.linspace(-np.pi / 4, np.pi / 4, 25)
    vec = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    outer = vec * np.array([fan_tray.edge_radius(v) for v in angles])[:, None] * 1000
    inner = vec * (60 / np.max(abs(vec), axis=1))[:, None]
    pts = np.concatenate([inner + t * (outer - inner) for t in np.linspace(0, 1, 7)])
    return coef * min(1, 2.5 / max(np.max(abs(basis(pts) @ coef)), 1e-9))


def main(out):
    rest = MOVING.parent / "rest-roll6"
    core_fit = json.loads((rest / "excursion-fit.json").read_bytes())
    core = core_fit["models"][core_fit["selected"]]
    tracks = records()
    archive = json.loads((PRIOR / "observed-grade-records.json").read_bytes())
    raw = json.loads((MOVING / "moving-side.json").read_bytes())
    shots = json.loads((MOVING / "lobe-shots.json").read_bytes())
    still.init()
    source = {}
    for n in (EARLY, STEP, RIGHT):
        if n == RIGHT:
            r = archive[n]
            t = np.r_[0, r["times"]]
            xy = np.array([r["pos"], *r["xy"]])
        else:
            r = shots[n + "/1.8"]
            a = [a for a in raw[n]["rows"] if a["t"] - 0.04 >= 1.0]
            t = np.array([v["t"] - 0.04 for v in a])
            xy = np.array([v["xy"] for v in a])
        still.reset(r, core, 1)
        source[n] = (t, xy, still.ENV.grade.copy())
    models = {"flat": [0.0] * 5}
    errors = {}
    details = {}
    for span in (0.26, 0.34):
        samples = {
            n: windows(t, x, g, core[1], span) for n, (t, x, g) in source.items()
        }
        details[str(span)] = samples
        for label, training in (
            ("step", [STEP]),
            ("early", [EARLY]),
            ("both", [EARLY, STEP]),
            ("all", [EARLY, STEP, RIGHT]),
        ):
            for pen in (0.016, 0.045):
                k = f"{label}-{span}-{pen}"
                coef = solve([r for n in training for r in samples[n]], pen)
                models[k] = coef.tolist()
                errors[k] = {
                    n: float(
                        np.mean(
                            [
                                np.linalg.norm(
                                    np.array(r["design"]) @ coef - r["target"]
                                )
                                ** 2
                                for r in rr
                            ]
                        )
                        ** 0.5
                    )
                    if rr
                    else None
                    for n, rr in samples.items()
                }
    save(
        out / "inferred-slope.json",
        {
            "models": models,
            "residual_slope": errors,
            "windows": details,
            "inputs": {n: g.tolist() for n, (_, _, g) in source.items()},
        },
    )
    outputs = []
    short = []
    for k, coef in models.items():
        still.ENV = RimEnv(0, None, right_surface=partial(height, coef=coef))
        jj = [(c, core, k, 0, r) for c, r in tracks.values()]
        gp = replay.gpu(jj, prepare)
        for j, b in zip(jj, gp, strict=True):
            a = replay.cpu(j, prepare)
            for z in (a, b):
                z["segments"] = metrics(z, j[-1])
            outputs.append({"model": k, "name": j[0]["name"], "cpu": a, "gpu": b})
        # Evaluate the held trajectory from identical measured short-segment positions and velocities.
        test = [
            (n, (r, core, 1))
            for n, r in shots.items()
            if n.startswith((EARLY, STEP)) or r.get("source") == RIGHT
        ]
        gb = still.gpu([j for _, j in test])
        short.extend(
            {"model": k, "name": n, "cpu": still.cpu(job), "gpu": b}
            for (n, job), b in zip(test, gb, strict=True)
        )
        print(k, [round(r["gpu"]["duration"], 2) for r in outputs[-2:]], flush=True)
    write_rows(out / "slope-full.jsonl.gz", outputs)
    write_rows(out / "slope-segments.jsonl.gz", short)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
