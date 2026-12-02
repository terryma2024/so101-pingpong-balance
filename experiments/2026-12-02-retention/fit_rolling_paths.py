"""Fit the rightward and wrist-driven rolling paths, then check the five prior records."""

import argparse
import gzip
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from current_fixed_replay import init as fixed_init
from current_fixed_replay import run as fixed_run
from qualify_contact import cases
from recorded_takeover import CAMERA_DELAY
from train_camera_feedback import save

from sim.retention_contact import Contact
from sim.retention_env import DATA, RetentionEnv

STUDY = Path(__file__).resolve().parent
PREVIOUS = STUDY / "evaluation/wrist-policy/current-motion6"
RIGHT, LIFTED, DIAGONAL = (
    "center-brake-push",
    "nov30-lifted-pulse-real",
    "advanced-preload-push",
)


def moving_records():
    sources = json.loads((DATA / "nov30-retention-fall-review.json").read_bytes())[
        "trials"
    ]
    records = {}
    for n, q, xy, v, _, bounds in cases():
        if bounds is None:
            continue
        src = sources["right" if n == RIGHT else "diagonal"]["fixed_hold_forecast"]
        with np.load(DATA / f"{n}.npz") as z:
            t, pts = z["wrist_s"] - src["start_s"], z["wrist_mm"]
        limit = bounds[0] if n == RIGHT else 0.35 - src["start_s"]
        records[n] = record(q, xy, v, t, pts, bounds, limit)
    (anchor,) = [
        r
        for r in json.loads((PREVIOUS / "takeover-states.json").read_bytes())
        if r["name"] == LIFTED and r["radius"] == 3
    ]
    if any(row != anchor["motor"] for row in anchor["future_enc"]):
        raise ValueError("observed motor moved after the takeover")
    with np.load(DATA / f"{LIFTED}.npz") as z:
        t = z["frame_host_s"] - z["action_start_host_s"] - CAMERA_DELAY - anchor["time"]
        pts = z["xy_mm"]
    bounds = np.array([2.68, 3.13]) - anchor["time"]
    records[LIFTED] = record(
        anchor["q"], anchor["position"], anchor["velocity"], t, pts, bounds, bounds[0]
    )
    return records


def record(q, xy, v, t, pts, bounds, limit):
    keep = (
        (t > 1.0e-7)
        & (t <= limit)
        & np.r_[True, np.diff(t) > 0]
        & np.isfinite(pts).all(axis=1)
    )
    t, pts = t[keep], pts[keep]
    # An isolated camera jump must disagree with BOTH adjacent observations and
    # their interpolated trajectory. Retain normal reversals and endpoint samples.
    excluded = []
    for i in range(1, len(t) - 1):
        before, after = t[i] - t[i - 1], t[i + 1] - t[i]
        interp = pts[i - 1] + (pts[i + 1] - pts[i - 1]) * before / (before + after)
        if (
            np.linalg.norm(pts[i] - interp) > 8
            and np.linalg.norm(pts[i] - pts[i - 1]) > before * 120
            and np.linalg.norm(pts[i] - pts[i + 1]) > after * 120
        ):
            excluded.append(i)
    sel = ~np.isin(np.arange(len(t)), excluded)
    return {
        "q": list(q),
        "pos": list(xy),
        "v": list(v),
        "times": t[sel].tolist(),
        "xy": pts[sel].tolist(),
        "excluded_s": t[~sel].tolist(),
        "bounds": list(bounds),
    }


def init(records):
    global ENV, RECORDS
    ENV, RECORDS = RetentionEnv(), records


def predict(task, full=False):
    n, p, spin = task
    r = RECORDS[n]
    dq = r["q"] - ENV.ref_pose
    ENV.reset(
        seed=7,
        options={
            "group": "nominal",
            "joints_deg": r["q"],
            "start_mm": r["pos"],
            "velocity_mm_s": r["v"],
            "spin_ratio": spin,
            "start_counts": [2089, 2344],
            "hold_counts": [2089, 2344],
            "contact": Contact(*p[:4]),
            "grade_deg": ENV.base_grade + [dq[4], -sum(dq[1:4])] + p[4:6],
            "shape": p[6:9],
            "center_offset_m": p[9],
            "horizon": 4.0,
        },
    )
    path = [r["pos"]]
    while True:
        _, _, fell, elapsed, _ = ENV.step([0, 0])
        path.append(ENV.truth[-1].copy())
        if fell or elapsed:
            break
    if not np.array_equal(ENV.start, ENV.enc):
        raise ValueError("fixed wrist moved")
    t, target = np.array(r["times"]), np.array(r["xy"])
    pred = np.column_stack(
        [np.interp(t, np.arange(len(path)) / 30, axis) for axis in np.array(path).T]
    )
    err = np.linalg.norm(pred - target, axis=1)
    duration = float(ENV.fall_s) if fell else 4.0
    err[t > duration] = 120.0
    result = {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "early_rmse": float(np.sqrt(np.mean(err[t <= 0.45] ** 2))),
        "duration": duration,
        "fell": bool(fell),
    }
    if full:
        result["prediction_mm"] = pred.tolist()
    return result


def parameters():
    # Either sign of one-half millimetre at the unsurveyed centre. The offset and
    # existing shape both meet the unmodified rim with zero height and slope.
    shapes = [(0.0, 0.0, 0.0)] + [
        (amp, angle, saddle)
        for amp in (-0.00035, 0.00035)
        for angle, saddle in (
            (0.0, 0.0),
            (np.pi / 2, 0.0),
            (np.pi / 4, 1.0),
            (0.0, -1.0),
        )
    ]
    return [
        (0.08, drag, 0.0008, 0.002, x, y, *shape, center)
        for drag, center, shape, x, y in itertools.product(
            (0.00015, 0.00025, 0.00035),
            (-0.0005, 0.0, 0.0005),
            shapes,
            (-0.35, 0.0, 0.35),
            (-0.35, 0.0, 0.35),
        )
    ]


def score(rows, bounds):
    duration = np.mean([r["duration"] for r in rows])
    return {
        "rmse": float(np.mean([r["rmse"] for r in rows])),
        "median_s": float(duration),
        "pass": bool(
            all(r["fell"] for r in rows)
            and bounds[0] - 0.5 <= duration <= bounds[1] + 0.5
        ),
    }


def simulate(params, rec, workers, offset):
    rows = []
    with ProcessPoolExecutor(workers, initializer=init, initargs=(rec,)) as pool:
        tasks = (
            (n, p, spin) for p in params for n in (RIGHT, LIFTED) for spin in (0.0, 1.0)
        )
        raw = list(pool.map(predict, tasks, chunksize=4))
    stagger = iter(raw)
    for i, p in enumerate(params, start=offset):
        row = {"id": i, "physics": p}
        for n in (RIGHT, LIFTED):
            cell = [next(stagger), next(stagger)]
            row[n] = dict(score(cell, rec[n]["bounds"]), spins=cell)
        rows.append(row)
    return rows


def refine(candidates, rec, seed, scale):
    rng = np.random.default_rng(seed)

    def loss(row, timing_weight):
        total = 0.0
        for n in (RIGHT, LIFTED):
            cell = row[n]
            lo, hi = rec[n]["bounds"]
            outside = max(0.0, lo - cell["median_s"], cell["median_s"] - hi)
            total += cell["rmse"] + timing_weight * (
                outside + sum(not x["fell"] for x in cell["spins"]) / 2
            )
        return total

    parents = set()
    for weight in (4, 16, 48):
        parents.update(
            tuple(r["physics"])
            for r in sorted(candidates, key=lambda r: loss(r, weight))[:9]
        )
    parents.update(
        tuple(r["physics"])
        for r in sorted(
            (r for r in candidates if r[RIGHT]["pass"] and r[LIFTED]["pass"]),
            key=lambda r: loss(r, 16),
        )[:10]
    )
    elite = np.array(sorted(parents))
    proposals = []
    for i in range(300):
        p = elite[i % len(elite)].copy()
        p[[1, 4, 5, 6, 7, 8, 9]] += (
            rng.normal(size=7)
            * scale
            * [0.000055, 0.14, 0.14, 0.00016, 0.35, 0.38, 0.00016]
        )
        p = np.clip(
            p,
            [
                0.08,
                0.0001,
                0.0008,
                0.002,
                -0.35,
                -0.35,
                -0.00075,
                -np.pi,
                -1.0,
                -0.00065,
            ],
            [0.08, 0.0004, 0.0008, 0.002, 0.35, 0.35, 0.00075, np.pi, 1.0, 0.00065],
        )
        proposals.append(tuple(p))
    return proposals


def main(out, workers, refine_from=None):
    out.mkdir(parents=True, exist_ok=True)
    rec = moving_records()
    save(out / "recordings.json", rec)
    if refine_from is None:
        params = parameters()
        rows = simulate(params, rec, workers, 0)
    else:
        with gzip.open(refine_from / "sweep.json.gz") as f:
            rows = json.load(f)["candidates"]
        params = [tuple(r["physics"]) for r in rows]
        for seed, scale in ((350117, 1.0), (220793, 0.55)):
            extra = refine(rows, rec, seed, scale)
            rows.extend(simulate(extra, rec, workers, len(rows)))
            params.extend(extra)
    good = [r for r in rows if r[RIGHT]["pass"] and r[LIFTED]["pass"]]
    held = list(cases())
    tasks = [
        (
            str(r["id"]),
            r["physics"],
            n,
            q,
            xy,
            v,
            h if b is None else 2 * (b[1] + 0.5) + 0.2,
            b,
            spin,
        )
        for r in good
        for n, q, xy, v, h, b in held
        if n != RIGHT
        for spin in ((0, 1) if b is not None else (1,))
    ]
    with ProcessPoolExecutor(workers, initializer=fixed_init) as pool:
        fixed = list(pool.map(fixed_run, tasks, chunksize=2))
    for r in good:
        key = str(r["id"])
        checked = {}
        for n, _, _, _, _, b in held:
            if n == RIGHT:
                continue
            cell = [x for x in fixed if x["name"] == n and x["model"] == key]
            if b is None:
                checked[n] = all(x["held"] for x in cell)
            else:
                checked[n] = (
                    not any(x["held"] for x in cell)
                    and b[0] - 0.5
                    <= np.mean([x["duration_s"] for x in cell])
                    <= b[1] + 0.5
                )
        r["fixed_pass"] = {n: bool(v) for n, v in checked.items()}
    viable = [r for r in good if all(r["fixed_pass"].values())]

    def rank(r):
        return (r[RIGHT]["rmse"] + r[LIFTED]["rmse"]) / 2

    shortlist = sorted(viable or good or rows, key=rank)
    chosen = [shortlist[0]]
    for r in shortlist[1:]:
        if (
            r["physics"][1] != chosen[0]["physics"][1]
            or r["physics"][6:] != chosen[0]["physics"][6:]
        ):
            chosen.append(r)
            break
    baseline = next(
        r
        for r in rows
        if tuple(r["physics"]) == (0.08, 0.00035, 0.0008, 0.002, 0, 0, 0, 0, 0, 0)
    )
    refs = {
        "baseline": baseline["id"],
        "right_only": min(rows, key=lambda r: r[RIGHT]["rmse"])["id"],
        "lifted_only": min(rows, key=lambda r: r[LIFTED]["rmse"])["id"],
    }
    init(rec)
    tracks = {
        i: {
            n: [predict((n, params[i], sp), full=True) for sp in (0.0, 1.0)]
            for n in rec
        }
        for i in set(refs.values()) | {r["id"] for r in chosen}
    }
    save(
        out / "fit.json",
        {
            "tested": len(rows),
            "both": len(good),
            "all_six": len(viable),
            "selected": [r["id"] for r in chosen],
            "selected_physics": [r["physics"] for r in chosen],
            "references": refs,
            "tracks": tracks,
        },
    )
    with (out / "sweep.json.gz").open("wb") as f:
        f.write(
            gzip.compress(
                json.dumps(
                    {"candidates": rows, "fixed": fixed}, allow_nan=False
                ).encode(),
                mtime=0,
            )
        )
    print(
        "models",
        len(rows),
        len(good),
        len(viable),
        "selected",
        [(r["id"], rank(r)) for r in chosen],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--refine-from", type=Path)
    args = parser.parse_args()
    main(args.out, args.workers, args.refine_from)
