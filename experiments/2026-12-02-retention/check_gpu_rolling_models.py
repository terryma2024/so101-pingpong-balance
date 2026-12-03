"""Replay archived fixed-wrist holds and launches to check rolling contact models on GPU."""

import argparse
import gzip
import json
from copy import copy
from pathlib import Path

import numpy as np
from qualify_contact import cases

from sim.retention_contact import Contact
from sim.retention_mjwarp import WarpRelease
from sim.retention_pulse import PulseEnv

STUDY = Path(__file__).resolve().parent
PRIOR = STUDY / "evaluation/wrist-policy/rolling-paths6"
MOTION = ("center-brake-push", "nov30-lifted-pulse-real", "advanced-preload-push")


def recordings():
    records = json.loads((PRIOR / "refined/recordings.json").read_bytes())
    independent = json.loads((PRIOR / "independent-release.json").read_bytes())
    records["independent"] = independent["physics_record"]
    for name in (*MOTION, "independent"):
        yield name, records[name], 4.0, (0, 1)
    for name, q, position, velocity, duration, bounds in cases():
        if bounds is None:
            yield name, {"q": q, "pos": position, "v": velocity}, duration, (1,)


def compare(record, path, fall_time):
    t = np.array(record["times"])
    prediction = np.column_stack(
        [np.interp(t, np.arange(len(path)) / 30, axis) for axis in np.array(path).T]
    )
    error = np.linalg.norm(prediction - record["xy"], axis=1)
    if fall_time is not None:
        error[t > fall_time] = 120.0
    early = error[t <= 0.45]
    return {
        "early_rmse_mm": float(np.sqrt(np.mean(early**2))),
        "rmse_mm": float(np.sqrt(np.mean(error**2))),
        "observed_fall_s": record["bounds"],
    }


def replay(name, record, duration, spins, params):
    env = PulseEnv(measured_domain=True, mirrored_profiles=True)
    sources, tags = [], []
    dq = record["q"] - env.ref_pose
    for model, p in params.items():
        for spin in spins:
            env.reset(
                seed=7,
                options={
                    "group": "nominal",
                    "profile": None,
                    "joints_deg": record["q"],
                    "grade_deg": env.base_grade + [dq[4], -sum(dq[1:4])] + p[4:6],
                    "shape": p[6:9],
                    "center_offset_m": p[9],
                    "interior_tilt_m": p[10:12] if len(p) >= 12 else None,
                    "local_relief_m": p[12:] if len(p) > 12 else None,
                    "contact": Contact(*p[:4]),
                    "start_counts": [2089, 2344],
                    "hold_counts": [2089, 2344],
                    "start_mm": record["pos"],
                    "velocity_mm_s": record["v"],
                    "spin_ratio": spin,
                    "horizon": duration,
                },
            )
            source = copy(env)
            source.m, source.d = copy(env.m), copy(env.d)
            sources.append(source)
            tags.append((model, spin))
    batch = WarpRelease(sources[0], 1, sources[1:])
    paths = [[w.truth[-1].copy()] for w in batch.worlds]
    while not batch.done.all():
        live = np.flatnonzero(~batch.done)
        batch.step([(0, 0)] * batch.size, [False] * batch.size)
        for i in live:
            paths[i].append(batch.worlds[i].truth[-1].copy())
    for (model, spin), world, path in zip(tags, batch.worlds, paths, strict=True):
        np.testing.assert_allclose(world.enc, world.start, rtol=0, atol=1.0e-5)
        held = world.fall_s is None or world.fall_s > duration
        row = {
            "recording": name,
            "model": model,
            "spin": spin,
            "held": bool(held),
            "time_s": duration if held else float(world.fall_s),
        }
        if "times" in record:
            row.update(compare(record, path, world.fall_s))
        yield row


def summarize(rows, models):
    summaries = []
    for model in models:
        sample = [r for r in rows if r["model"] == model]
        quiet = [r for r in sample if "observed_fall_s" not in r]
        checks = {}
        for name in (*MOTION, "independent"):
            pair = [r for r in sample if r["recording"] == name]
            lo, hi = pair[0]["observed_fall_s"]
            t = np.mean([r["time_s"] for r in pair])
            checks[name] = {
                "both_fell": all(not r["held"] for r in pair),
                "interval_error_s": float(max(lo - t, t - hi, 0)),
                "early_rmse_mm": float(np.mean([r["early_rmse_mm"] for r in pair])),
            }
        passed = all(r["held"] for r in quiet) and all(
            checks[name]["both_fell"] and checks[name]["interval_error_s"] <= 0.5
            for name in MOTION
        )
        summaries.append(
            {
                "model": model,
                "compatible": passed,
                "static_holds": sum(r["held"] for r in quiet),
                "motion": checks,
            }
        )
    return summaries


def main(path, *, outline_models=False):
    if outline_models:
        fit = json.loads(
            (PRIOR.parent / "outline-control6/observed-grade-fit.json").read_bytes()
        )
        params = {key: fit["models"][key] for key in fit["accepted"]}
    else:
        with gzip.open(PRIOR / "refined/sweep.json.gz") as stream:
            bank = json.load(stream)["candidates"]
        params = {
            r["id"]: r["physics"]
            for r in bank
            if r["center-brake-push"]["pass"] and r["nov30-lifted-pulse-real"]["pass"]
        }
    rows = []
    for name, record, duration, spins in recordings():
        rows.extend(replay(name, record, duration, spins, params))
    data = json.dumps(
        {"rows": rows, "models": summarize(rows, params)}, allow_nan=False
    ).encode()
    path.write_bytes(gzip.compress(data, mtime=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="Destination for the gzipped JSON report"
    )
    parser.add_argument(
        "--outline-models",
        action="store_true",
        help="Replay the archived fan models with local height corrections",
    )
    args = parser.parse_args()
    main(args.output, outline_models=args.outline_models)
