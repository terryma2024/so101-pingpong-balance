"""Check paired cohorts and summarize the measured-path and pulse experiments."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from current_motion_fit import TRAIN, init, replay
from fit_rolling_paths import LIFTED, PREVIOUS
from train_camera_feedback import PARENT, save
from train_rolling_feedback import SEEDS


def read(path):
    with gzip.open(path) as f:
        return list(map(json.loads, f))


def metrics(rows):
    return {
        "n": len(rows),
        "mean_s": float(np.mean([r["time_s"] for r in rows])),
        "full": sum(r.get("held", r.get("censored")) for r in rows),
        "low_latches": sum(r.get("latched_low", False) for r in rows),
        "pulses": sum(r.get("pulse_tick") is not None for r in rows),
    }


def paired(rows, keys, n):
    by = defaultdict(list)
    for r in rows:
        by[r["policy"]].append(r)
    ids = None
    for cell in by.values():
        keys_for_policy = {tuple(r[k] for k in keys) for r in cell}
        if (
            len(keys_for_policy) != len(cell)
            or len(cell) != n
            or (ids is not None and keys_for_policy != ids)
        ):
            raise ValueError("missing or unmatched release")
        ids = keys_for_policy
    return {k: metrics(v) for k, v in by.items()}


def main(out):
    src = out / "refined"
    with gzip.open(src / "sweep.json.gz") as f:
        fits = json.load(f)["candidates"]
    physics = {
        r["id"]: r["physics"]
        for r in fits
        if r.get("fixed_pass") and all(r["fixed_pass"].values())
    }
    clips = json.loads((PREVIOUS / "recordings.json").read_bytes())
    init(clips)
    driven = {}
    for m, p in physics.items():
        rows = [replay((n, p)) for n in clips]
        driven[m] = {
            "rows": rows,
            "trained3": float(
                np.mean([r["rmse_mm"] for r in rows if r["name"] in TRAIN])
            ),
            "other7": float(
                np.mean([r["rmse_mm"] for r in rows if r["name"] not in TRAIN])
            ),
        }
    selection = json.loads((out / f"selection-{SEEDS[0]}.json").read_bytes())
    reserved = selection["reserved_physics"]
    trained = selection["training_physics"]
    original = read(out / "takeover.jsonl.gz")
    new = read(out / "guarded-takeover.jsonl.gz")
    new.extend(
        r
        for r in original
        if r["policy"] in ("parent", "hold-register") and r["model"] in physics
    )
    key = ("name", "radius", "model", "spin", "delay")
    takeover = {}
    for name, models, loaded, count in (
        ("trained", trained, True, 12),
        ("reserved", reserved, True, 12),
        ("other_states", reserved, False, 60),
    ):
        sub = [
            r for r in new if r["model"] in models and (r["name"] == LIFTED) == loaded
        ]
        takeover[name] = paired(sub, key, count)
    dev = read(out / "guarded-dev.jsonl.gz") + read(PARENT.parent / "gain3.jsonl.gz")
    all_dev = paired(dev, ("id",), 720)
    gate = paired(
        [r for r in dev if r["group"] == "combined" and r["moving"]], ("id",), 72
    )
    broad = defaultdict(dict)
    for group in sorted({r["group"] for r in dev}):
        for moving in (False, True):
            broad[group]["moving" if moving else "rest"] = paired(
                [r for r in dev if r["group"] == group and r["moving"] == moving],
                ("id",),
                72,
            )
    stroke = json.loads((out / "loaded-stroke.json").read_bytes())
    stroke_summary = paired(
        stroke["interventions"],
        ("pitch_fit", "model", "spin", "delay"),
        stroke["accepted"] * len(reserved) * 2,
    )
    long = paired(read(out / "long.jsonl.gz"), ("draw", "model", "spin", "delay"), 24)
    cross = {}
    for file, n in (
        ("cross-backend-validation.json", 12),
        ("cross-backend-long.json", 24),
    ):
        trials = json.loads((out / file).read_bytes())
        cohort = {}
        for backend in ("cpu", "gpu"):
            data = [
                dict(
                    r[backend],
                    policy=r["cpu"]["policy"],
                    model=r["cpu"]["model"],
                    spin=r["cpu"]["spin"],
                    delay=r["cpu"]["delay"],
                    draw=r.get("draw"),
                )
                for r in trials
            ]
            cohort[backend] = paired(data, ("model", "spin", "delay", "draw"), n)
        cross[file] = cohort
    final_dev = read(out / "cross-backend-dev.jsonl.gz")
    cross["development"] = paired(final_dev, ("id",), 720)
    cross["hard_moving"] = paired(
        read(out / "cross-backend-gate.jsonl.gz"), ("id",), 72
    )
    cross["loaded_stroke"] = paired(
        read(out / "cross-backend-stroke.jsonl.gz"),
        ("pitch_fit", "model", "spin", "delay"),
        128,
    )
    save(
        out / "summary.json",
        {
            "takeover": takeover,
            "long": long,
            "hard_moving": gate,
            "dev": all_dev,
            "groups": broad,
            "actuator_sensitivity": stroke_summary,
            "driven_replay": driven,
            "cross_backend": cross,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
