"""Test frozen wrists at both surveyed-camera starts and a separately calibrated side-camera focal length."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fit_joint_tip_origins import sources
from fit_table_pair import forecast, scene
from fit_wrist_response import load
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks
from train_return_axis import read
from train_surveyed_lift import inputs
from train_table_pair_wrist import bounded_controls, jobs


def representatives(out, group):
    data = load(
        out
        / (
            "joint-table-verified.jsonl.gz"
            if group == "table"
            else "joint-physics-verified.jsonl.gz"
        )
    )
    bank = read(out / f"joint-{group}-frozen.json")
    scores = {}
    for k in bank:
        rr = [r for r in data if r["key"] == k]
        if len(rr) == 16 and all(r["in_window"] and r["rmse"] is not None for r in rr):
            scores[k] = max(
                np.mean([r["rmse"] for r in rr if r["index"] == label])
                for label in {r["index"] for r in rr}
            )
    return {k: bank[k] for k in sorted(scores, key=scores.get)[:2]}


def main(out, workers):
    origins, _, _ = sources(out)
    tracks = read(out / "side-paths.json")
    camera = read(out / "side-camera-calibration.json")
    focal = str(camera["focal"])
    shapes = {g: representatives(out, g) for g in ("table", "tip")}
    assert all(len(b) == 2 for b in shapes.values())
    save(out / "camera-transfer-shapes.json", {g: list(b) for g, b in shapes.items()})
    fits = read(out / "high-roll-records.json")
    table = read(out / "side-table-control-selection.json")["chosen"]
    tip = read(out / "roll-freeze.json")
    base, par, _ = inputs(out.parent / "surveyed-tip6")
    actors = bounded_controls(base) | {"incumbent": base}
    arguments = []
    for name in tracks:
        group, index = name.split("-")
        opt = dict(
            origins[name + "@side"], xy=camera["fits"][name][focal]["joint"]["xy"]
        )
        origins[name + "@diameter"] = opt
        for source in ("wrist", "side", "diameter"):
            key = name + "@" + source
            for k, sh in shapes[group].items():
                for mu in (0.04, 0.06):
                    for spin in (0, 1):
                        arguments.append((origins[key], key, k, sh, mu, spin))
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=(actors,)
    ) as pool:
        rr = list(pool.map(forecast, arguments, chunksize=2))
        passive = [
            (scene(*args, r["v"], 3), {}, "fixed", "passive")
            for args, r in zip(arguments, rr, strict=True)
        ]
        native = list(pool.map(evaluate, passive, chunksize=3))
        work = []
        for args, r in zip(arguments, rr, strict=True):
            c = scene(*args, r["v"], 60)
            group, index = r["index"].split("@")[0].split("-")
            f = table[index] if group == "table" else tip[str(3 - int(index))]
            recipes = {"recorded": {}, "selected": f["prepare"]}
            pairs = [
                ("recorded", "incumbent"),
                ("selected", "fixed"),
                ("selected", f["actor"]),
            ]
            tasks = jobs([c], pairs, recipes, par, fits, "test")
            work.extend(
                j
                for j in tasks
                if j[0]["id"].endswith(("/prior/prior/1", "/refit/refit/0.5"))
            )
        cpu = list(pool.map(evaluate, work, chunksize=3))
    write_rows(out / "camera-wrist-cpu.jsonl.gz", cpu)
    raw = gpu_checks(passive, native, None, batch_size=48)
    verified = []
    for r, s in zip(rr, raw, strict=True):
        lo, hi = r["window"]
        verified.append(
            dict(
                r,
                gpu_s=s["gpu"]["time_s"],
                in_window=all(lo <= v <= hi for v in (r["fall"], s["gpu"]["time_s"])),
            )
        )
    write_rows(out / "camera-physics.jsonl.gz", verified)
    paired = gpu_checks(
        work, cpu, base, batch_size=48, actor_configs=dict(actors, fixed=base)
    )
    assert len(paired) == len(work)
    write_rows(out / "camera-wrist-paired.jsonl.gz", paired)
    # Right-censoring at 60 s can hide later drift. Extend all paired successes without reselection.
    ids = [i for i, r in enumerate(paired) if r["censored"] and r["gpu"]["censored"]]
    long = []
    for i in ids:
        c, p, a, k = work[i]
        long.append((dict(c, options=dict(c["options"], horizon=300)), p, a, k))
    if long:
        with ProcessPoolExecutor(
            workers, initializer=initialize, initargs=(actors,)
        ) as pool:
            cpu = list(pool.map(evaluate, long))
        results = gpu_checks(
            long, cpu, base, batch_size=48, actor_configs=dict(actors, fixed=base)
        )
    else:
        results = []
    save(out / "camera-long.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=20)
    a = p.parse_args()
    main(a.out, a.workers)
