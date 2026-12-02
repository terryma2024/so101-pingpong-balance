"""Train camera-predictive wrist feedback on measured launch poses and difficult releases."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from current_motion_fit import BASE, TRAIN
from qualify_contact import cases as measured_launches
from settled_roll_study import write_rows
from train_camera_feedback import PARENT, save
from train_prepared_feedback import releases as mixed

from sim import eval_retention as ev
from sim.retention_env import DATA
from sim.retention_feedback import HIGH, LOW
from sim.retention_forecast import ForecastFeedback, fit_velocity

SEEDS = (3178475, 7492001, 9634623)
VALID = 6572327


def current_cases(out, names, seed, horizon, replicas, *, qualified=False):
    cals = json.loads((out / "recordings.json").read_bytes())
    flat = json.loads((out / "fit.json").read_bytes())["results"]["best"]["parameters"]
    curve = json.loads((out / "response.json").read_bytes())["selected"]
    hypotheses = [(*BASE, 0.0, 0.0, 0.0), (*flat, 0.0, 0.0, 0.0), curve]
    if qualified:
        hypotheses = json.loads((out / "qualified.json").read_bytes())["ensemble"]
    vels = {n: v for n, _, _, v, _, _ in measured_launches()}
    directions = {
        "quiet": [0, 0],
        "right": vels["center-brake-push"],
        "diagonal": vels["advanced-preload-push"],
    }
    with np.load(DATA / "nov30-height-correction.npz") as z:
        h, t, l, r = z["height_handle_tip_left_right_mm"]
        g = np.degrees(np.arctan2([r - l, t - h], z["span_mm"]))
        reference = z["base_deg"]
    for ni, n in enumerate(names):
        c = cals[n]
        dq = np.array(c["q"]) - reference
        grade = g + [dq[4], -sum(dq[1:4])]
        launches = {
            name: (c["start_mm"], velocity) for name, velocity in directions.items()
        }
        if qualified:
            xy, frame = np.array(c["camera_mm"]), np.array(c["camera_s"])
            crossed = np.flatnonzero(
                (frame > 0) & (np.linalg.norm(xy - c["start_mm"], axis=1) >= 3.0)
            )
            if len(crossed):
                j = crossed[0]
                window = slice(j - 2, j + 1)
                launches["observed-motion"] = (
                    xy[j].tolist(),
                    fit_velocity(frame[window], xy[window], 1.0),
                )
        for di, (direction, (start, v)) in enumerate(launches.items()):
            for ri in range(replicas):
                run_seed = int(
                    np.random.SeedSequence([seed, ni, di, ri]).generate_state(1)[0]
                )
                rng = np.random.default_rng(run_seed)
                spin = rng.uniform(0, 1)
                lag = int(rng.integers(3))
                for model, pars in enumerate(hypotheses):
                    yield {
                        "id": f"camera-{n}-{direction}-{ri}-{model}",
                        "seed": run_seed,
                        "group": "nominal",
                        "moving": di > 0,
                        "family": model,
                        "domain": "camera",
                        "source": n,
                        "direction": direction,
                        "contact": list(pars[:4]),
                        "options": {
                            "group": "nominal",
                            "horizon": horizon,
                            "joints_deg": c["q"],
                            "start_counts": c["enc"][0],
                            "hold_counts": c["hold"],
                            "start_mm": start,
                            "velocity_mm_s": list(v),
                            "spin_ratio": spin,
                            "pitch_delay_ticks": lag,
                            "grade_deg": (grade + pars[4:6]).tolist(),
                            "shape": list(pars[6:]),
                            "empty_wrist_directions": [0, -1],
                        },
                    }


def train_cases(out, seed):
    batch = mixed(seed, 0, 8)
    for c in batch:
        c["options"].pop("contact", None)
    more = [
        c
        for c in ev.cases("dev6", 36, 8, True, release_seed=seed + 731)
        if c["group"] == "combined" and c["moving"]
    ]
    rng = np.random.default_rng(seed)
    for profile in ("left-low", "right-low", "tip-low", None):
        cell = [c for c in more if c["options"]["profile"] == profile]
        batch.extend(
            dict(cell[i], domain="hard")
            for i in rng.choice(len(cell), 3, replace=False)
        )
    return batch + list(current_cases(out, TRAIN, seed + 311, 8, 1))


def initialize():
    ev.init_worker([("parent", PARENT)], True, baseline_preparation=[0, -1])


def simulate(task):
    c, label, cfg = task
    if cfg is not None:
        ev.PULSES[label] = (ForecastFeedback, cfg)
        ev.PREPARATIONS[label] = cfg["empty_wrist_directions"]
    row = ev.run_one((c, label))
    if row["low_ticks"] or row["latched_low"] or row["pulse_tick"] is not None:
        raise ValueError("ordinary policy issued low target")
    return dict(
        row,
        domain=c.get("domain"),
        source=c.get("source"),
        direction=c.get("direction"),
        seed=c["seed"],
    )


def configs(seed, cam, parent):
    rng = np.random.default_rng(seed)
    center = np.asarray(parent["parameters"])
    for j in range(13):
        p = (
            center
            if j < 5
            else np.clip(
                center + rng.normal(size=len(center)) * (HIGH - LOW) * 0.14, LOW, HIGH
            )
        )
        if j < 5:
            obs = (
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.5, 0.25, 0.0),
                (1.0, 0.25, 0.0),
                (1.0, 0.25, 24.0),
            )[j]
        else:
            obs = (
                rng.uniform(0.35, 1.0),
                rng.uniform(0, 0.4),
                float(rng.choice([0, 14, 24, 32])),
            )
        yield {
            "kind": "prepared-forecast-feedback-v1",
            "seed": seed,
            "parameters": p.tolist(),
            "window": cam["window"],
            "shrink": cam["shrink"],
            "forecast_control": obs,
            "empty_wrist_directions": [0, -1],
        }


def main(out, workers):
    parent = json.loads(PARENT.read_bytes())
    cam = json.loads((out / "velocity.json").read_bytes())
    validate = json.loads((out / "fit.json").read_bytes())["validation"]
    fixed = []
    used = set()
    with ProcessPoolExecutor(workers, initializer=initialize) as pool:
        for seed in SEEDS:
            batch = train_cases(out, seed)
            pop = list(configs(seed, cam, parent))
            unique = {c["seed"] for c in batch}
            if len(unique) != 69 or used.intersection(unique):
                raise ValueError("training seed overlap")
            used.update(unique)
            tasks = ((c, str(j), cfg) for j, cfg in enumerate(pop) for c in batch)
            rows = list(pool.map(simulate, tasks, chunksize=3))
            seconds = np.array([r["time_s"] for r in rows]).reshape(
                len(pop), len(batch)
            )
            masks = np.array(
                [
                    [c.get("domain") == "camera" for c in batch],
                    [c["group"] == "combined" and c["moving"] for c in batch],
                ]
            )
            # Balance the measured layouts, difficult moving, and remaining general training cases.
            scores = np.mean(
                [seconds[:, m].mean(1) for m in (*masks, ~masks.any(0))], axis=0
            )
            best = int(scores.argmax())
            path = out / f"forecast-{seed}.json"
            save(path, pop[best])
            history = {
                "cases": batch,
                "candidates": pop,
                "seconds": seconds.tolist(),
                "selected": best,
                "scores": scores.tolist(),
                "policy_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            (out / f"train-{seed}.json.gz").write_bytes(
                gzip.compress(json.dumps(history, allow_nan=False).encode(), mtime=0)
            )
            fixed.append((str(seed), pop[best]))
            print(
                "trained", seed, best, float(scores[0]), float(scores[best]), flush=True
            )
        fresh = list(current_cases(out, validate, VALID, 60, 3))
        dev = list(ev.cases("dev6", 72, 60, True))
        for name, batch, policies in (
            (
                "current",
                fresh,
                [("parent", None), ("fixed", None), ("rule", None), *fixed],
            ),
            ("dev", dev, fixed),
        ):
            unique = {c["seed"] for c in batch}
            if used.intersection(unique):
                raise ValueError("evaluation release overlap")
            used.update(unique)
            rows = list(
                pool.map(
                    simulate,
                    ((c, label, cfg) for c in batch for label, cfg in policies),
                    chunksize=2,
                )
            )
            write_rows(out / f"{name}.jsonl.gz", rows)
            print(name, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=24)
    args = p.parse_args()
    main(args.out, args.workers)
