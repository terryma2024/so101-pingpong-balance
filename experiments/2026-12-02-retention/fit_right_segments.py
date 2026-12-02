"""Fit shared fan relief using short fixed-wrist replays restarted along two recorded paths."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fit_interior_tilt import DIAGONAL, LIFTED, RIGHT, SIDE, collect, cpu, init, records
from fit_printed_relief import parameters, qualify
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_empty_level import PRIOR


def segments(rec, omega, step=0.27):
    segments = []
    for name in (RIGHT, LIFTED):
        r = rec[name]
        t = np.array([0, *r["times"]])
        xy = np.array([r["pos"], *r["xy"]])
        for tau in np.arange(0, t[-1] - 0.23, step):
            start = int(np.argmin(abs(t - tau)))
            local = np.abs(t - t[start]) <= 0.26
            dt = t[local] - t[start]
            if start:
                # Symmetric local fit is for offline identification only. The controller
                # gets a separately estimated velocity using only hand-clear images received.
                smooth = np.polyfit(dt, xy[local], 2, w=np.exp(-((dt / 0.21) ** 2)))
                pos, v = smooth[2], smooth[1]
            else:
                pos, v = r["pos"], r["v"]
            j = np.flatnonzero((t > t[start] + 0.08) & (t <= t[start] + 0.37))
            if len(j) < 2:
                continue
            sub = dict(
                r,
                pos=list(pos),
                v=list(v),
                times=(t[j] - t[start]).tolist(),
                xy=xy[j].tolist(),
                horizon=float(t[j[-1]] - t[start] + 0.01),
            )
            segments.append(
                (
                    name,
                    float(t[start]),
                    sub,
                    omega if name == LIFTED and start == 0 else 1,
                )
            )
    return segments


def vector_out(rows, segments):
    errors = []
    for row, (name, time, rec, spin) in zip(rows, segments, strict=True):
        errors.extend((np.asarray(row["prediction"])[-1] - rec["xy"][-1]).tolist())
    return np.array(errors)


def main(out, workers):
    out.mkdir(parents=True, exist_ok=True)
    old = PRIOR.parent / "printed-spin6"
    launch = json.loads((old / "launch.json").read_bytes())
    rec = records()
    omega = launch["omega"]["print"]
    segs = segments(rec, omega)
    base = launch["models"]["151/0/0"].copy()
    base[2] = 0.0014
    models = {}
    info = {}
    offsets = np.array([0.18, 0.16, 0.16, *([0.18] * 9)])
    with ProcessPoolExecutor(workers, initializer=init) as pool:

        def evaluate(vecs, gen):
            ids = []
            for j, vec in enumerate(vecs):
                i = f"{gen}-{j:03d}"
                models[i] = parameters(base, vec)
                ids.append(i)
            tasks = [(s, models[i], spin) for i in ids for _, _, s, spin in segs]
            rows = list(pool.map(cpu, tasks, chunksize=3))
            errs = []
            for j, i in enumerate(ids):
                ee = vector_out(rows[j * len(segs) : (j + 1) * len(segs)], segs)
                errs.append(ee)
                info[i] = {
                    "delta": vecs[j].tolist(),
                    "errors_mm": ee.tolist(),
                    "rms": float(np.sqrt(np.mean(ee**2))),
                }
            return ids, np.stack(errs)

        vec = np.zeros(12)
        for loop in range(6):
            _center, errs = evaluate(
                [
                    vec,
                    *[vec + x for x in np.diag(offsets)],
                    *[vec - x for x in np.diag(offsets)],
                ],
                f"jac{loop}",
            )
            jac = (errs[1:13] - errs[13:]).T / (2 * offsets)
            trial = [vec]
            for penalty in (0.1, 0.35, 0.8, 1.8):
                lhs = np.vstack([jac, penalty * np.eye(len(vec))])
                rhs = np.r_[-errs[0], -penalty * vec]
                update = np.linalg.lstsq(lhs, rhs, rcond=0.001)[0]
                for scale in (0.25, 0.55, 0.85, 1.2):
                    trial.append(np.clip(vec + scale * update, -2.5, 2.5))
            ids, e = evaluate(trial, f"line{loop}")
            best = int(np.argmin(np.mean(e * e, axis=1)))
            vec = trial[best]
            print(loop, ids[best], info[ids[best]]["rms"], flush=True)
        # A physically useful calibration must also track the full two paths.
        selected = sorted(info, key=lambda i: info[i]["rms"])
        check = []
        used = set()
        for i in selected:
            key = tuple(np.round(models[i], 9))
            if key not in used:
                used.add(key)
                check.append(i)
            if len(check) == 28:
                break
        check += ["parent"]
        models["parent"] = launch["models"]["151/0/0"]
    # Validate the original release without restarting. Screen the three quiet
    # records separately so their long horizon does not slow the short falls.
    jobs = [
        (i, n, s)
        for i in check
        for n in (RIGHT, LIFTED, DIAGONAL, SIDE)
        for s in ([omega] if n == LIFTED else [0, 1])
    ]
    rows = collect(jobs, rec, models, workers)
    still = collect(
        [(i, n, 1) for i in check for n, r in rec.items() if "quiet_s" in r],
        rec,
        models,
        workers,
    )
    write_rows(out / "paths.jsonl.gz", rows)
    write_rows(out / "quiet.jsonl.gz", still)
    tests = qualify(check, rec, rows, still)

    def errors(i):
        return [
            r[b]["rmse"]
            for n in (RIGHT, LIFTED)
            for b in ("cpu", "gpu")
            for r in rows
            if r["id"] == i and r["record"] == n and r["spin"] != 0
        ]

    accepted = sorted(
        [i for i in check if all(tests[i].values())],
        key=lambda i: max(errors(i)) + 0.25 * sum(errors(i)),
    )
    save(
        out / "physical-fit.json",
        {
            "segments": segs,
            "models": models,
            "local_fit": info,
            "checked": check,
            "pass": tests,
            "whole_track_errors": {i: errors(i) for i in check},
            "accepted": accepted,
        },
    )
    print("accepted", [(i, errors(i)) for i in accepted[:4]], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    main(args.out, args.workers)
